"""RLDD videolarından saniyede bir yüz vektörü (transfer öğrenme). Kaggle'da, veri seti bağlıyken çalışır; GPU gerekmez.

Göz ölçümleri (EAR, kırpma) yüzün yalnızca birkaç noktasına bakar. Yüz ifadesi için eğitilmiş CLIP ViT-B/16 (RAF-DB + KDEF,
canlıdaki model) yüzün tamamından 768 sayılık bir vektör çıkarır; göz kapağının ağırlaşması, yüz kaslarının gevşemesi gibi
noktalarla ölçülemeyen ipuçlarını taşıyabilir. Sınıflandırma son katmandan önceki vektörle yapılır, ağ yeniden eğitilmez.

- Her videonun ilk 10 dakikası (göz ölçümleriyle aynı), saniyede 1 kare. Yüz, canlı programın hattıyla hizalanır
  (MediaPipe, 640 piksele küçültme, canli/hizala.py); yüz bulunmayan saniye boş kalır.
- Görüntü saklanmaz; yalnızca vektör (float16) ve 7 ifade olasılığı yazılır.

    python yorgunluk/derin_oznitelik.py --cikti /kaggle/working/derin
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
UZANTI = {".mp4", ".mov", ".avi", ".m4v", ".mkv", ".3gp"}
SURE_SN, ADIM_SN = 600, 1.0


def videolar(kok: Path) -> list[dict]:
    satir = []
    for y in sorted(p for p in kok.rglob("*") if p.suffix.lower() in UZANTI):
        m, kat = re.match(r"^(10|5|0)(?:_(\d))?$", y.stem), re.search(r"Fold(\d)", str(y), re.IGNORECASE)
        if m and kat:
            satir.append({"yol": str(y), "kat": int(kat[1]), "kisi": y.parent.name + (f"p{m[2]}" if m[2] else ""), "durum": int(m[1])})
    return satir


_olcer = None


def yuzler(v: dict) -> tuple[dict, np.ndarray, np.ndarray]:
    """(video, saniyeler, 100x100 hizalı yüzler)."""
    import cv2

    global _olcer
    sys.path[:0] = [str(KOK / "canli"), str(KOK / "yorgunluk")]
    from hizala import hizala
    from yuz import AGIZ, SAG_GOZ, SOL_GOZ, YuzOlcer, model_yolu

    cv2.setNumThreads(1)
    if _olcer is None:
        _olcer = YuzOlcer(model_yolu(KOK / "modeller"), video=False)
    k = cv2.VideoCapture(v["yol"])
    fps = k.get(cv2.CAP_PROP_FPS)
    fps = fps if 5 < fps < 121 else 30.0
    t, yuz, i, sonraki = [], [], 0, 0.0
    while i / fps < SURE_SN and k.grab():
        if i / fps >= sonraki:
            sonraki += ADIM_SN
            tamam, kare = k.retrieve()
            if tamam:
                o = 640 / max(kare.shape[:2])
                n = _olcer.olc(cv2.resize(kare, None, fx=o, fy=o, interpolation=cv2.INTER_AREA), 0)[1]
                if n is not None:
                    n = n / o
                    try:
                        yuz.append(hizala(kare, n[list(SAG_GOZ)].mean(0), n[list(SOL_GOZ)].mean(0), n[list(AGIZ)].mean(0)))
                        t.append(i / fps)
                    except ValueError:
                        pass
        i += 1
    return v, np.array(t, np.float32), np.array(yuz, np.uint8).reshape(-1, 100, 100, 3)


def vektor_modeli(onnx_yolu: Path, hedef: Path) -> Path:
    """Son katmanın girdisini de çıktı yapar: (skor, vektör)."""
    import onnx

    m = onnx.load(str(onnx_yolu))
    uretici = {c: n for n in m.graph.node for c in n.output}
    sabit = {i.name for i in m.graph.initializer}
    n = uretici[m.graph.output[0].name]
    while n.op_type == "Add":
        n = uretici[next(g for g in n.input if g not in sabit)]
    assert n.op_type in ("Gemm", "MatMul"), n.op_type
    m.graph.output.append(onnx.helper.make_tensor_value_info(n.input[0], onnx.TensorProto.FLOAT, None))
    onnx.save(m, str(hedef))
    return hedef


def vektor_oturumu(model: Path, gecici: Path) -> tuple:
    """(ONNX oturumu, ayar): ifade skorları ve 768 sayılık vektör birlikte çıkar."""
    import onnxruntime as ort

    ayar = json.loads(model.with_suffix(".json").read_text())
    oturum = ort.InferenceSession(str(vektor_modeli(model, gecici)), ort.SessionOptions(), providers=["CPUExecutionProvider"])
    return oturum, ayar


def vektor_hesapla(oturum, ayar: dict, yuz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """100x100 hizalı BGR yüzler -> (vektör float16 [n, 768], ifade olasılığı float16 [n, 7]). Ayna görüntü kullanılmaz."""
    import cv2

    ort_, sapma = np.array(ayar["ortalama"], np.float32), np.array(ayar["sapma"], np.float32)
    vek, olas = np.zeros((len(yuz), 768), np.float16), np.zeros((len(yuz), 7), np.float16)
    for i in range(0, len(yuz), 32):
        g = np.stack([cv2.resize(cv2.cvtColor(y, cv2.COLOR_BGR2RGB), (ayar["boyut"],) * 2, interpolation=cv2.INTER_LINEAR) for y in yuz[i : i + 32]])
        g = ((g.astype(np.float32) / 255 - ort_) / sapma).transpose(0, 3, 1, 2)
        skor, e = oturum.run(None, {"yuz": g})
        e = e[:, 0] if e.ndim == 3 else e
        vek[i : i + 32] = e
        olas[i : i + 32] = np.exp(skor - skor.max(1, keepdims=True)) / np.exp(skor - skor.max(1, keepdims=True)).sum(1, keepdims=True)
    return vek, olas


def main() -> None:

    a = argparse.ArgumentParser()
    a.add_argument("--veri", type=Path, default=Path("/kaggle/input"))
    a.add_argument("--model", type=Path, default=None, help="duygu_clip_vit_kdef.onnx (verilmezse --veri altında aranır)")
    a.add_argument("--cikti", type=Path, required=True)
    a.add_argument("--isci", type=int, default=3)
    a = a.parse_args()
    a.cikti.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(KOK / "yorgunluk"))
    from yuz import model_yolu

    model_yolu(KOK / "modeller")  # işçiler başlamadan bir kez indirilir; aynı anda indirince dosya adları çakışıyor
    model = a.model or next(a.veri.rglob("duygu_clip_vit_kdef.onnx"))
    oturum, ayar = vektor_oturumu(model, Path("/tmp/vektor.onnx"))
    v = [x for x in videolar(a.veri) if not (a.cikti / f"kat{x['kat']}_kisi{x['kisi']}_durum{x['durum']}.npz").exists()]
    print(len(v), "video", flush=True)
    with Pool(a.isci) as h:
        for n, (x, t, yuz) in enumerate(h.imap_unordered(yuzler, v), 1):
            vek, olas = vektor_hesapla(oturum, ayar, yuz)
            np.savez_compressed(a.cikti / f"kat{x['kat']}_kisi{x['kisi']}_durum{x['durum']}.npz", t=t, vektor=vek, olasilik=olas)
            print(f"[{n}/{len(v)}] {Path(x['yol']).parent.name}/{Path(x['yol']).name}: {len(t)} yüz", flush=True)
    os.remove("/tmp/vektor.onnx")


if __name__ == "__main__":
    main()

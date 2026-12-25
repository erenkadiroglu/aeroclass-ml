"""Poz verilmiş yüzlerde dış test: KDEF'in eğitimde hiç kullanılmayan 20 kişisi (duygu/kdef.py).

Fotoğraflar canlı programın yüz hattıyla hizalanmıştır; sonuç, canlıda kameraya bakarak yapılan ifadelerin ne kadar doğru
okunduğunu gösterir. RAF-DB ile eğitilen ağlar burada yalnızca test edilir; "_kdef" ağlarının eğitiminde bu kişiler yoktu.

    python duygu/kdef_test.py --modeller vgg19 clip_vit clip_vit_l clip_vit_kdef clip_vit_l_kdef clip_vit_l_kdef+clip_vit_kdef
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from kdef import liste
from veri import KOK, SINIFLAR

ONBELLEK = KOK / "veri" / "duygu_olasilik"
SONUC = KOK / "sonuclar" / "duygu"


def olasilik(ad: str, d: pd.DataFrame, kume: str = "test") -> np.ndarray:
    """d: KDEF'in o kümesi. Önce eğitimin kaydettiği olasılıklar ("test_kdef", "dogrulama_kdef"), yoksa ONNX modelle hesaplanır."""
    yol = ONBELLEK / f"{ad}.npz"
    if yol.exists() and f"{kume}_kdef" in (o := np.load(yol)):
        return o[f"{kume}_kdef"]
    yol = ONBELLEK / f"{ad}_kdef_{kume}.npz"
    if yol.exists():
        return np.load(yol)[kume]
    import onnxruntime as ort
    from torchvision import transforms as T

    m = KOK / "modeller" / f"duygu_{ad}.onnx"
    b = json.loads(m.with_suffix(".json").read_text(encoding="utf-8"))
    hazirla = T.Compose([T.Resize((b["boyut"], b["boyut"])), T.ToTensor(), T.Normalize(b["ortalama"], b["sapma"])])
    o = ort.InferenceSession(str(m), providers=[p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()])
    parca = []
    for i in range(0, len(d), 16):
        x = np.stack([hazirla(Image.open(y).convert("RGB")).numpy() for y in d.yol[i : i + 16]])
        s = o.run(None, {"yuz": x})[0] + o.run(None, {"yuz": x[:, :, :, ::-1].copy()})[0]  # eğitimdeki test gibi: yüz ve aynası
        e = np.exp(s - s.max(1, keepdims=True))
        parca.append(e / e.sum(1, keepdims=True))
    p = np.concatenate(parca)
    np.savez_compressed(yol, **{kume: p})
    return p


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--modeller", nargs="+", required=True)
    a = a.parse_args()
    d = liste()
    d = d[d.kume == "test"].reset_index(drop=True)
    satir = []
    for ad in a.modeller:
        o = np.mean([olasilik(m, d) for m in ad.split("+")], axis=0).argmax(1)  # "a+b": olasılıkların ortalaması
        r = recall_score(d.sinif, o, average=None, labels=range(7))
        satir.append({"Model": ad, "Doğruluk": accuracy_score(d.sinif, o), "F1 (macro)": f1_score(d.sinif, o, average="macro"), **{s: v for s, v in zip(SINIFLAR, r, strict=True)}})
        np.savetxt(SONUC / f"kdef_hata_matrisi_{ad}.csv", confusion_matrix(d.sinif, o, labels=range(7)), fmt="%d", delimiter=",")
    t = pd.DataFrame(satir).round(3)
    t.to_csv(SONUC / "kdef.csv", index=False)
    print(f"KDEF test: {d.kisi.nunique()} kişi, {len(d)} fotoğraf (sınıf başına doğru okunma oranı)")
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()

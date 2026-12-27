"""Eğitilmiş ağların olasılıklarını ortalamak tek modelden iyi mi? Seçim doğrulama kümesinde yapılır, teste bir kez bakılır.

    python duygu/birlestir.py --modeller vgg19 xception convnext efficientnet

Seçim açgözlü ileri seçimdir (Caruana vd., 2004): doğrulamada en iyi tek ağla başlanır, her adımda doğrulama F1'ini en çok
artıran ağ eklenir; artış 0,002'nin altına düşünce durulur. Bütün birleşimleri denemek (9 ağda 511) doğrulama kümesine aşırı uyar.
Test kümesinde en iyi tek ağa göre fark, fotoğraflar yeniden örneklenerek %95 güven aralığıyla verilir.

--kdef: doğrulamaya KDEF'in 10 kişisi eklenir (poz verilmiş yüzler, duygu/kdef.py); KDEF'in 20 test kişisindeki doğruluk da yazılır.
    python duygu/birlestir.py --kdef --modeller clip_vit_l clip_vit clip_vit_l_kdef clip_vit_kdef --onceki clip_vit_l
    python duygu/birlestir.py --kdef --modeller clip_vit_l clip_vit clip_vit_l_kdef clip_vit_kdef clip_vit_l_kdef_expw clip_vit_kdef_expw --onceki clip_vit_l_kdef clip_vit_kdef

modeller/duygu_<ad>.onnx dosyalarını kullanır; olasılıklar veri/duygu_olasilik/ altında saklanır.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from veri import KOK, liste

ONBELLEK = KOK / "veri" / "duygu_olasilik"


def olasilik(ad: str, d: pd.DataFrame) -> dict[str, np.ndarray]:
    yol = ONBELLEK / f"{ad}.npz"
    if yol.exists():
        return dict(np.load(yol))
    import onnxruntime as ort
    from torchvision import transforms as T

    m = KOK / "modeller" / f"duygu_{ad}.onnx"
    b = json.loads(m.with_suffix(".json").read_text(encoding="utf-8"))
    hazirla = T.Compose([T.Resize((b["boyut"], b["boyut"])), T.ToTensor(), T.Normalize(b["ortalama"], b["sapma"])])
    o = ort.InferenceSession(str(m), providers=[p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()])
    sonuc = {}
    for kume in ("dogrulama", "test"):
        yollar, parca = d[d.kume == kume].yol.tolist(), []
        for i in range(0, len(yollar), 16):
            x = np.stack([hazirla(Image.open(y).convert("RGB")).numpy() for y in yollar[i : i + 16]])
            s = o.run(None, {"yuz": x})[0] + o.run(None, {"yuz": x[:, :, :, ::-1].copy()})[0]
            e = np.exp(s - s.max(1, keepdims=True))
            parca.append(e / e.sum(1, keepdims=True))
        sonuc[kume] = np.concatenate(parca)
    ONBELLEK.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(yol, **sonuc)
    return sonuc


EN_AZ_ARTIS = 0.002


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--modeller", nargs="+", required=True)
    a.add_argument("--onceki", nargs="+", help="karşılaştırılacak eski model ya da grup (verilmezse en iyi tek ağ)")
    a.add_argument("--kdef", action="store_true", help="doğrulamaya KDEF'in 10 kişisini ekle, KDEF testini de yaz")
    a = a.parse_args()
    d = liste()
    y = {k: d[d.kume == k].sinif.values for k in ("dogrulama", "test")}
    p = {ad: olasilik(ad, d) for ad in a.modeller}
    if a.kdef:
        from kdef import liste as kdef_liste
        from kdef_test import olasilik as kdef_olasilik

        k = kdef_liste()
        kv, kt = (k[k.kume == x].reset_index(drop=True) for x in ("dogrulama", "test"))
        y["dogrulama"], y["test_kdef"] = np.r_[y["dogrulama"], kv.sinif.values], kt.sinif.values
        for ad in a.modeller:
            p[ad] = {"dogrulama": np.r_[p[ad]["dogrulama"], kdef_olasilik(ad, kv, "dogrulama")], "test": p[ad]["test"], "test_kdef": kdef_olasilik(ad, kt, "test")}

    def puan(grup: list[str]) -> dict:
        o = {k: np.mean([p[g][k] for g in grup], axis=0).argmax(1) for k in y}
        kdef = {"KDEF doğruluk": accuracy_score(y["test_kdef"], o["test_kdef"])} if "test_kdef" in y else {}
        return {"Model": " + ".join(grup), "Doğrulama F1": f1_score(y["dogrulama"], o["dogrulama"], average="macro"), "Doğruluk": accuracy_score(y["test"], o["test"]), "F1 (macro)": f1_score(y["test"], o["test"], average="macro"), **kdef, "_o": o["test"]}

    tekler = sorted((puan([m]) for m in a.modeller), key=lambda r: -r["Doğrulama F1"])
    grup, yol = [tekler[0]["Model"]], [tekler[0]]
    while len(grup) < len(a.modeller):
        aday = max((puan([*grup, m]) for m in a.modeller if m not in grup), key=lambda r: r["Doğrulama F1"])
        if aday["Doğrulama F1"] - yol[-1]["Doğrulama F1"] < EN_AZ_ARTIS:
            break
        grup, yol = aday["Model"].split(" + "), [*yol, aday]

    r, ref = np.random.default_rng(0), puan(a.onceki) if a.onceki else tekler[0]
    dogru_g, dogru_t = yol[-1]["_o"] == y["test"], ref["_o"] == y["test"]
    fark = [np.mean(dogru_g[i] - dogru_t[i].astype(float)) for i in (r.integers(0, len(y["test"]), len(y["test"])) for _ in range(2000))]
    print(f"Seçilen: {yol[-1]['Model']} | testte {ref['Model']} ile arasındaki doğruluk farkı "
          f"{dogru_g.mean() - dogru_t.mean():+.3f} (%95 aralık {np.percentile(fark, 2.5):+.3f} / {np.percentile(fark, 97.5):+.3f})")
    s = pd.DataFrame([{k: v for k, v in x.items() if k != "_o"} for x in yol + tekler[1:]]).round(3)
    s.insert(1, "Adım", [*range(1, len(yol) + 1), *[""] * (len(tekler) - 1)])
    print(s.to_string(index=False))
    np.savetxt(KOK / "sonuclar" / "duygu" / "hata_matrisi_birlesik.csv", confusion_matrix(y["test"], yol[-1]["_o"]), fmt="%d", delimiter=",")
    s.to_csv(KOK / "sonuclar" / "duygu" / "birlestirme.csv", index=False)


if __name__ == "__main__":
    main()

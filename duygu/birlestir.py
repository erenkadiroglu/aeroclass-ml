"""Eğitilmiş ağların olasılıklarını ortalamak tek modelden iyi mi? Seçim doğrulama kümesinde yapılır, teste bir kez bakılır.

    python duygu/birlestir.py --modeller vgg19 xception convnext efficientnet

modeller/duygu_<ad>.onnx dosyalarını kullanır; olasılıklar veri/duygu_olasilik/ altında saklanır.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations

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


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--modeller", nargs="+", required=True)
    a = a.parse_args()
    d = liste()
    y = {k: d[d.kume == k].sinif.values for k in ("dogrulama", "test")}
    p, satir = {ad: olasilik(ad, d) for ad in a.modeller}, []
    for n in range(1, len(a.modeller) + 1):
        for grup in combinations(a.modeller, n):
            o = {k: np.mean([p[g][k] for g in grup], axis=0).argmax(1) for k in y}
            satir.append({"Model": " + ".join(grup), "Doğrulama F1": f1_score(y["dogrulama"], o["dogrulama"], average="macro"), "Doğruluk": accuracy_score(y["test"], o["test"]), "F1 (macro)": f1_score(y["test"], o["test"], average="macro")})
    s = pd.DataFrame(satir).round(3).sort_values("Doğrulama F1", ascending=False)
    print(s.to_string(index=False))
    secilen = s.Model.iloc[0].split(" + ")
    o = np.mean([p[g]["test"] for g in secilen], axis=0).argmax(1)
    np.savetxt(KOK / "sonuclar" / "duygu" / "hata_matrisi_birlesik.csv", confusion_matrix(y["test"], o), fmt="%d", delimiter=",")
    s.to_csv(KOK / "sonuclar" / "duygu" / "birlestirme.csv", index=False)


if __name__ == "__main__":
    main()

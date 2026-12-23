"""Dış sınav: RAF-DB ile eğitilen modeller, hiç görmedikleri FER2013 test fotoğraflarında ne yapıyor?

    python duygu/fer2013.py --model modeller/duygu_vgg19.onnx [--parca 0/2]

FER2013 48×48 gri ve farklı kırpılmıştır; burada başarının düşmesi beklenir. Model seçimi için kullanılmaz.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "canli"))
from duygu_modeli import DuyguModeli  # noqa: E402

KLASOR = ["surprise", "fear", "disgust", "happy", "sad", "angry", "neutral"]  # RAF-DB sınıf sırası


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--model", type=Path, required=True)
    a.add_argument("--veri", type=Path, default=KOK / "veri" / "fer2013" / "test")
    a = a.parse_args()
    yol = [(y, i) for i, k in enumerate(KLASOR) for y in sorted((a.veri / k).glob("*.jpg"))]
    m = DuyguModeli(a.model)
    p = np.array([m.olasilik(cv2.imread(str(y))).argmax() for y, _ in yol])
    g = np.array([i for _, i in yol])
    ad = a.model.stem.removeprefix("duygu_")
    c = confusion_matrix(g, p, labels=range(7))
    np.savetxt(KOK / "sonuclar" / "duygu" / f"fer2013_{ad}.csv", c, fmt="%d", delimiter=",")
    f1 = 2 * np.diag(c) / (c.sum(0) + c.sum(1))
    print(pd.Series({"model": ad, "n": len(g), "dogruluk": round((g == p).mean(), 3), "f1": round(f1.mean(), 3), "en sık sınıf": round(np.bincount(g).max() / len(g), 3)}).to_dict())


if __name__ == "__main__":
    main()

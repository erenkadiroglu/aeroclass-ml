"""Karanlık ve kumlu görüntüde göz kırpmalar hâlâ seçilebiliyor mu? Canlıdaki "ışık yetersiz" uyarısının sınırı buradan gelir.

    python canli/isik_testi.py --klip KLASOR

Klasördeki gerçek videolar (her alt klasör ya da ad başı bir kişi) karartılıp kumlanır ve temiz hâlinin ölçümüyle kıyaslanır.
Bu bozulmuş görüntüler yalnızca bu dayanıklılık sınavında kullanılır; hiçbir modelin eğitimine girmez.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from calistir import EN_AZ_NETLIK, EN_AZ_PARLAKLIK, KOK, YuzOlcer, model_yolu, yuz_isigi

BOZMA = [(1, 0), (1, 5), (1, 10), (1, 20), (0.6, 2.5), (0.6, 5), (0.4, 0), (0.4, 2.5), (0.25, 0), (0.25, 2.5)]  # (ışık çarpanı, kum sapması)


def olc(a: tuple[Path, tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Klip → (göz açıklığı dizisi, yüzün parlaklığı ve netliği)."""
    yol, (isik, kum) = a
    cv2.setNumThreads(1)
    o, r, k, i, ear, q = YuzOlcer(model_yolu(KOK / "modeller")), np.random.default_rng(1), cv2.VideoCapture(str(yol)), 0, [], []
    while k.grab():
        if i % 2 == 0:
            kare = np.clip(k.retrieve()[1] * isik + r.normal(0, 1, (int(k.get(4)), int(k.get(3)), 3)) * kum, 0, 255).astype(np.uint8)
            m, n = o.olc(kare, i / 30)
            ear.append(m[2])
            if n is not None and i % 30 == 0:
                (x1, y1), (x2, y2) = n.min(0).clip(0).astype(int), n.max(0).astype(int)
                q.append(yuz_isigi(kare[y1:y2, x1:x2]))
        i += 1
    o.kapat()
    return np.array(ear, float), np.median(q, axis=0) if q else np.zeros(2)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--klip", type=Path, required=True)
    a.add_argument("--kisi", type=int, default=8)
    a = a.parse_args()
    ilk = {}
    for y in sorted(a.klip.rglob("*.avi")):
        ilk.setdefault(y.stem[:6], y)
    yollar = list(ilk.values())[: a.kisi]
    isler = list(product(yollar, BOZMA))
    with ProcessPoolExecutor(4) as h:
        s = dict(zip(isler, h.map(olc, isler), strict=True))
    satir = []
    for y, b in isler:
        temiz, ear = s[y, (1, 0)][0], s[y, b][0]
        kapali, bulunan = temiz < 0.8 * np.nanpercentile(temiz, 90), ear < 0.8 * np.nanpercentile(ear, 90)
        satir.append([*b, (kapali & bulunan).sum(), kapali.sum(), *s[y, b][1]])
    d = pd.DataFrame(satir, columns=["Işık", "Kum", "yakalanan", "kapali", "Parlaklık", "Netlik"])
    d["Işık yeterli"] = (d["Parlaklık"] >= EN_AZ_PARLAKLIK) & (d["Netlik"] >= EN_AZ_NETLIK)
    g = d.groupby(["Işık", "Kum"], sort=False)
    t = pd.DataFrame({"Yakalanan göz kapanması": g.yakalanan.sum() / g.kapali.sum(), "Parlaklık": g["Parlaklık"].median(), "Netlik": g["Netlik"].median(), "Işık yeterli denen": g["Işık yeterli"].mean()}).round(3)
    print(f"{len(yollar)} kişi\n{t.to_string()}")
    t.to_csv(KOK / "sonuclar" / "yorgunluk" / "isik.csv")


if __name__ == "__main__":
    main()

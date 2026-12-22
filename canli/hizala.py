"""Yüzü RAF-DB'nin düzenine getirir: gözler ve ağız, eğitim fotoğraflarındaki yerlerine oturtulur.

Şablon, RAF-DB eğitim kümesinden rastgele 500 fotoğrafın yüz bulunan ve düz bakan 420'sinde ölçüldü
(100×100 görüntüde ortalama konum; sapma 1–2 piksel).
"""

from __future__ import annotations

import cv2
import numpy as np

SABLON = np.array([[24.7, 34.7], [73.2, 34.6], [49.3, 75.1]], np.float32)  # görüntüde soldaki göz, sağdaki göz, ağız


def hizala(bgr: np.ndarray, sag_goz: np.ndarray, sol_goz: np.ndarray, agiz: np.ndarray, boyut: int = 100) -> np.ndarray:
    m, _ = cv2.estimateAffinePartial2D(np.float32([sag_goz, sol_goz, agiz]), SABLON * (boyut / 100), method=cv2.LMEDS)
    if m is None:
        raise ValueError("yüz hizalanamadı")
    return cv2.warpAffine(bgr, m, (boyut, boyut), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)

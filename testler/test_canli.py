"""Canlı hattın hesap parçalarını sınar (kamera ve model gerekmez)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "canli"))
cv2 = pytest.importorskip("cv2")
from hizala import SABLON, hizala  # noqa: E402


def test_hizalama_noktalari_sablona_oturtur():
    kare = np.zeros((400, 400, 3), np.uint8)
    aci, olcek = np.deg2rad(20), 1.7  # eğik ve büyük bir yüz
    d = np.array([[np.cos(aci), -np.sin(aci)], [np.sin(aci), np.cos(aci)]])
    n = (SABLON - 50) @ d.T * olcek + 200
    for i, (x, y) in enumerate(n):
        cv2.circle(kare, (round(x), round(y)), 4, tuple(255 if j == i else 0 for j in range(3)), -1)
    y = hizala(kare, *n)
    for i, hedef in enumerate(SABLON):
        satir, sutun = np.nonzero(y[:, :, i] > 100)
        assert np.allclose([sutun.mean(), satir.mean()], hedef, atol=1.5)

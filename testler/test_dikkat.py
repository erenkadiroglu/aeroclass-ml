"""Dikkat özniteliklerinin kamera konumundan bağımsız ve eksik yüze dayanıklı olduğunu sınar."""

import importlib.util
from pathlib import Path

import numpy as np

_s = importlib.util.spec_from_file_location("dikkat_oznitelik", Path(__file__).resolve().parents[1] / "dikkat" / "oznitelik.py")
oz = importlib.util.module_from_spec(_s)
_s.loader.exec_module(oz)


def _ornek() -> np.ndarray:
    r = np.random.default_rng(0)  # yalnızca kod sınaması; eğitimde kullanılmaz
    return np.hstack([r.normal(0, 5, (60, 3)), r.uniform(0, 1, (60, 52))])


def test_kamera_acisi_sonucu_degistirmez():
    x = _ornek()
    y = x.copy()
    y[:, :3] += [20, -15, 5]
    assert np.allclose(oz.pencere_oznitelik(x), oz.pencere_oznitelik(y))
    assert len(oz.pencere_oznitelik(x)) == len(oz.ADLAR) == len(set(oz.ADLAR))


def test_yuz_azsa_sonuc_verilmez():
    x = _ornek()
    x[:30] = np.nan
    assert oz.pencere_oznitelik(x) is None
    x = _ornek()
    x[:10] = np.nan
    assert np.isfinite(oz.pencere_oznitelik(x)).all()

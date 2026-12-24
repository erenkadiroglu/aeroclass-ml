"""Öznitelik hesabını, cevabı elle bilinen sinyallerle sınar. Buradaki sinyaller yalnızca testtir, eğitime girmez."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "yorgunluk"))
from oznitelik import Kirp, SECILI, kalibre, pencereler  # noqa: E402


def sinyal(sn=60, kirpma_araligi=6, kirpma_suresi=0.4, acik=0.30, fps=15):
    t = np.arange(0, sn, 1 / fps)
    ear = np.full(t.size, acik)
    for b in np.arange(2, sn, kirpma_araligi):
        ear[(t >= b) & (t < b + kirpma_suresi)] = acik / 6
    return pd.DataFrame({"t": t, "yuz": 1.0, "ear": ear, "mar": 0.05, "yaw": 0.0, "pitch": 5.0, "roll": 0.0, "goz_kapali": 0.0, "cene_acik": 0.0, "yuz_px": 90.0})


def test_kirpma_sayisi_ve_suresi():
    o = pencereler(sinyal()).iloc[0]
    assert o.kirpma_dk == pytest.approx(10, abs=0.5)
    assert o.kirpma_ort_sn == pytest.approx(0.4, abs=0.05)
    assert o.perclos == pytest.approx(2 / 30, abs=0.01)


def test_goz_yapisi_sonucu_degistirmez():
    dar, genis = pencereler(sinyal(acik=0.20)).iloc[0], pencereler(sinyal(acik=0.40)).iloc[0]
    assert dar.ear_ort == pytest.approx(genis.ear_ort, abs=1e-3)
    assert dar.perclos == pytest.approx(genis.perclos)


def test_esneme_ve_konusma_ayrilir():
    d = sinyal()
    d.loc[(d.t >= 10) & (d.t < 13), "mar"] = 0.8
    assert pencereler(d).iloc[0].esneme_sn_orani == pytest.approx(3 / 30, abs=0.01)
    d = sinyal()
    d.loc[(d.t % 1) < 0.3, "mar"] = 0.8  # kısa açılıp kapanan ağız: konuşma
    assert pencereler(d).iloc[0].esneme_sn_orani == 0


def test_yuz_gorunmuyorsa_pencere_atilir():
    d = sinyal()
    d.loc[(d.t % 10) < 5, "yuz"] = 0  # her pencerenin yarısı yüzsüz
    assert pencereler(d).empty


def test_kalibre_kisinin_kendi_normaline_gore_fark_verir():
    p = pencereler(sinyal())
    k = kalibre(p, p.iloc[0])
    assert list(k.columns[: len(SECILI)]) == SECILI
    assert np.allclose(k.filter(like="_fark").iloc[0], 0)


def test_kirp_uc_degeri_egitim_araligina_ceker():
    x = np.arange(101.0).reshape(-1, 1)
    assert Kirp().fit(x).transform([[1e6]])[0, 0] == pytest.approx(98)

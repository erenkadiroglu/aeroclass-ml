"""Canlı durum kuralları: telefon, başı çevirme, takip numarası değişimi, çift kutu."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mediapipe")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "canli"))
import calistir as c  # noqa: E402


def kisi(yon=0.0, telefon=False, yorgun=None):
    k = c.Kisi(None, np.array([0, 0, 100, 200.0]), 0.0)
    k.yonler = [0.0] * 60
    k.ham.extend((i / 6, [yon] + [0.0] * 54) for i in range(60))
    k.telefon.extend([telefon] * 8)
    k.dikkat.extend([0.1] * 6)
    k.yorgun = yorgun
    return k


def test_durum_ve_nedeni():
    assert kisi().durum(0.5) == ("odaklanmış", "")
    assert kisi(telefon=True, yorgun=0.9).durum(0.5) == ("dikkati dağınık", "telefon")
    assert kisi(yon=40).durum(0.5) == ("dikkati dağınık", "başka yöne bakıyor")
    assert kisi(yon=10).durum(0.5)[0] == "odaklanmış"
    assert kisi(yorgun=0.9).durum(0.5)[0] == "uykulu"


def test_ayni_kisiye_cift_kutu_sayilmaz():
    a, b, d = np.array([0, 0, 100, 200.0]), np.array([3, 2, 104, 199.0]), np.array([90, 0, 190, 200.0])
    assert [n for n, _ in c.tekille([(7, b), (2, a), (5, d)])] == [2, 5]


def test_numarasi_degisen_kisi_normalini_korur():
    a = object.__new__(c.Analiz)
    k = kisi()
    a.kisiler, a.taze, a.en_cok = {1: k}, 1.5, 8
    a._yeni_kisi(9, np.array([5, 0, 105, 200.0]), 3.0, {9})
    assert a.kisiler == {9: k}


def test_telefon_yalnizca_kisinin_yanindaysa_onun_sayilir():
    k = np.array([100, 100, 200, 300.0])
    assert c.elinde(np.array([190, 200, 215, 230.0]), k)
    assert not c.elinde(np.array([260, 200, 280, 230.0]), k)


def test_titreyen_kutu_kadraji_oynatmaz():
    k = np.array([100, 100, 200, 300.0])
    assert not c.oynadi(k, k + 8) and c.oynadi(k, k + 30)


def test_yuz_gorunmezken_yalnizca_telefon_soylenir():
    a = object.__new__(c.Analiz)
    a.esik, a.taze = 0.5, 1.5
    for k, beklenen in ((kisi(telefon=True), "telefon"), (kisi(yorgun=0.9), None)):
        k.son, k.yuz_son = 10.0, 0.0
        assert (a.durumu(k, 10.0) or (None, None))[1] == beklenen


def test_los_ortamda_uykulu_denmez():
    r = np.random.default_rng(0)
    yuz = np.clip(np.linspace(40, 160, 100)[None, :, None] * np.ones((100, 100, 3)), 0, 255)
    parlak, net = c.yuz_isigi(yuz.astype(np.uint8))
    assert parlak > c.EN_AZ_PARLAKLIK and net > c.EN_AZ_NETLIK
    assert c.yuz_isigi(np.clip(yuz * 0.2 + r.normal(0, 5, yuz.shape), 0, 255).astype(np.uint8))[1] < c.EN_AZ_NETLIK
    k = kisi()
    k.isik.extend([False] * 5)
    assert k.bekleme(0.0) == "ışık yetersiz"

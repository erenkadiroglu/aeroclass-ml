"""Sistem doğrulamasının puanlaması: elle kurulmuş kısa bir zaman çizelgesinde olaylar doğru sayılıyor mu?"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "canli"))
import sistem_testi as st  # noqa: E402


def test_senaryo_sabit_ve_tam():
    a, b = st.senaryo(), st.senaryo()
    assert a == b  # aynı tohum, aynı sıra
    assert a[0][0] == "normal" and a[0][2] == st.ALISMA_SN
    sayi = {t: n for t, _, _, n in st.OLAYLAR}
    sayi["bas"] = 4
    for tur, n in sayi.items():
        assert sum(p[0] == tur for p in a) == n
    assert [p[0] for p in a][-2] == "uykulu"
    assert all(a[i][0] == "normal" for i in range(0, len(a), 2))  # her olaydan sonra dinlenme


def test_kapanma_yalniz_uzun_olanlar():
    t = np.arange(0, 60, 1 / 15)
    ear = np.full(len(t), 0.30)
    ear[(t > 40) & (t < 40.3)] = 0.05  # göz kırpma: sayılmaz
    ear[(t > 50) & (t < 53)] = 0.05  # 3 sn kapanma
    k = st.kapanmalar(pd.DataFrame({"t": t, "yuz": 1, "ear": ear}))
    assert len(k) == 1 and 49.9 < k[0][0] < 50.2 and k[0][1] - k[0][0] > 2.5


def test_puanla():
    t = np.arange(0, 200, 0.5)
    karar = pd.DataFrame({"t": t, "sayi": 1, "durum": "odaklanmış", "neden": "", "ifade": "nötr", "yorgun": 0.2})
    karar.loc[(t >= 152) & (t <= 160), ["durum", "neden"]] = ["dikkati dağınık", "telefon"]  # 2 sn gecikmeyle yakalandı
    karar.loc[(t >= 171) & (t <= 176), "ifade"] = "mutlu"
    karar.loc[(t >= 181) & (t <= 190), "sayi"] = 0
    karar.loc[(t >= 130) & (t <= 131), "neden"] = "telefon"  # normal oturuşta 1 sn yanlış alarm
    olaylar = [
        {"tur": "telefon", "bas": 150, "son": 162},
        {"tur": "mutlu", "bas": 170, "son": 176},
        {"tur": "saskin", "bas": 140, "son": 146},  # hiç görülmedi
        {"tur": "yok", "bas": 180, "son": 190},
    ]
    o, y = st.puanla(karar, pd.DataFrame(columns=["t", "yuz", "ear"]), {"alisma_sn": 120, "olaylar": olaylar})
    assert o.yakalandi.tolist() == [True, True, False, True]
    assert o.gecikme_sn.iloc[0] == 2
    assert 0 < y["Telefon yanlış alarmı"] < 0.1
    assert y["Kişi sayısı doğru (kararların oranı)"] == 1.0

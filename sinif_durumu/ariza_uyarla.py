"""Arıza modelini bizim sensörlerin çözünürlüğüne uyarlar: python sinif_durumu/ariza_uyarla.py

Özgün model 0,01 °C adımlı sensörlerle eğitildi. DHT11 en çok 1 °C adımla ölçtüğü için o model sağlam sensöre sürekli
"arızalı" diyor (sonuclar/sinif_durumu/ariza.csv). Burada aynı yöntem (One-Class SVM, nu = 0,01, aynı üç öznitelik),
aynı gerçek CESI ölçümlerinin bizim sensörlerin adımına yuvarlanmış hâliyle eğitilir; yeni ölçüm üretilmez.

Düzen bizim sınıfla aynıdır: ana sensör pencere tarafında (F9D ↔ Sol DS18B20), yedekler sınıfın ortasında ve tahta
tarafında (F98, F94 ↔ Orta ve Sağ DHT11). Yedeklerden biri kopabileceği için tek yedekli hâllerin modeli ayrıdır.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from cesi import SENSORLER, oku
from sinif_model import AYNI_DEGER, MODEL_YOLU
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

ANA, YEDEKLER = "F9D", {"": ("F98", "F94"), "orta": ("F98",), "sag": ("F94",)}
DS18B20_C, DHT11_C = 0.0625, (0.1, 1.0)  # DHT11 kartları sürümüne göre 0,1 ya da 1 °C adımla okur
SABIT_HAREKET_C, SICRAMA_C, NU = 1.5, 2.5, 0.01


def sicakliklar(c: pd.DataFrame) -> pd.DataFrame:
    """Yedek sensörlerin ana sensörle kalıcı farkı (ortanca) çıkarılır; sınıfta aynısını `Takip.kalibre` yapar."""
    t = c[[f"sicaklik_{s}_C" for s in SENSORLER]].dropna().set_axis(SENSORLER, axis=1)
    for y in YEDEKLER[""]:
        t[y] += (t[ANA] - t[y]).median()
    return t


def yuvarla(s, adim: float | None):
    return s if adim is None else (s / adim).round() * adim


def cift(t: pd.DataFrame, ana: str, yedek: tuple[str, ...], ana_adim: float | None, yedek_adim: float | None):
    return yuvarla(t[ana], ana_adim), pd.concat([yuvarla(t[y], yedek_adim) for y in yedek], axis=1).mean(axis=1)


def oznitelik(s: pd.Series, r: pd.Series) -> pd.DataFrame:
    f = s - r
    hareket = np.log((s.rolling(6).std() + 0.01) / (r.rolling(6).std() + 0.01))
    return pd.DataFrame({"fark": f, "fark_degisim": f.diff().abs(), "hareket": hareket})


def egitim_satirlari(t: pd.DataFrame, sec: np.ndarray, yedek: tuple[str, ...]) -> np.ndarray:
    """`sec`: kullanılacak satırlar (gün bazlı ölçümde eğitim günleri)."""
    return np.concatenate([oznitelik(*cift(t, ANA, yedek, DS18B20_C, a))[sec].dropna().values for a in DHT11_C])


def egit(x: np.ndarray) -> tuple[StandardScaler, OneClassSVM]:
    z = StandardScaler().fit(x)
    return z, OneClassSVM(nu=NU, gamma="scale").fit(z.transform(x))


def alarm(supheli: np.ndarray, s: pd.Series, r: pd.Series, sabit_hareket: float) -> np.ndarray:
    """`sinif_model.ariza` kuralının bütün satırlara uygulanmış hâli."""
    ptp = lambda q: q.rolling(6).max() - q.rolling(6).min()
    t = pd.Series(supheli | ((ptp(s) < AYNI_DEGER) & (ptp(r) > sabit_hareket)).values)
    return (t & t.shift(1, fill_value=False)).values | ((s - r).diff().abs() > SICRAMA_C).values


if __name__ == "__main__":
    c = oku()
    t = sicakliklar(c)
    ders = c.ders[t.index].values
    with np.load(MODEL_YOLU, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    for ad, sec, yedek in [(f"{a}_{k}".rstrip("_"), q, y) for a, q in [("ders", ders), ("dersdisi", ~ders)] for k, y in YEDEKLER.items()]:
        z, m = egit(egitim_satirlari(t, sec, yedek))
        d |= {f"{ad}_ort": z.mean_, f"{ad}_olcek": z.scale_, f"{ad}_vektor": m.support_vectors_, f"{ad}_agirlik": m.dual_coef_[0], f"{ad}_sabit": m.intercept_[0], f"{ad}_gama": np.float64(m._gamma)}
        print(ad, "destek vektörü:", len(m.support_vectors_))
    bilgi = json.loads(str(d["bilgi"])) | {"sabit_hareket_C": SABIT_HAREKET_C, "ariza": "DS18B20 ana, DHT11 yedek"}
    np.savez_compressed(MODEL_YOLU, **d | {"bilgi": np.array(json.dumps(bilgi, ensure_ascii=False))})
    print(f"{MODEL_YOLU} güncellendi")

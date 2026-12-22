"""SDU üniversite binası verisinden (Schwee ve ark., 2019, CC0) öznitelik tablosu üretir.

Etiket: kapı üstündeki 3B kameraların kişi sayımı. Girdi: CO2, sıcaklık, nem, ışık, havalandırma.

Kurallar
- Yalnızca `original` klasörü kullanılır. `filleddata` ara değerleri doldurulmuş sürümdür, gerçek ölçüm değildir.
- Her satır yalnızca o ana kadarki ölçümleri görür (geleceğe bakmak yok).
- Saat ve gün öznitelik olarak verilmez: model sensörleri değil ders programını ezberlerdi.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parents[1]
HAM = KOK / "veri" / "sdu" / "original"
ODALAR = {1: ("derslik", 461.48), 2: ("calisma_alani_1", 418.75), 3: ("calisma_alani_2", 418.75)}
SENSORLER = {"co2": "co2", "sicaklik": "temperature", "nem": "humidity", "isik": "Illuminance", "havalandirma": "vav"}
ADIM_DK = 10

TEMEL = ["co2", "co2_fark_10", "co2_fark_20", "co2_fark_30", "co2_taban_ustu", "sicaklik", "sicaklik_fark_30", "nem", "nem_fark_30", "hacim"]
ISIK = ["isik", "isik_ort_30"]
HAVALANDIRMA = ["havalandirma", "havalandirma_ort_30", "atilan_co2"]
OZNITELIKLER = TEMEL + ISIK + HAVALANDIRMA


def _oku(dosya: str, oda: int) -> pd.DataFrame:
    d = pd.read_csv(HAM / f"{dosya}_room_{oda}.csv")
    return pd.DataFrame(
        {
            "gun": d["DayId"].astype(int),
            "dk": pd.to_timedelta(d["Time"]).dt.total_seconds() / 60,
            "deger": d[f"room_{oda}"].astype(float),
        }
    ).sort_values(["dk", "gun"])


def _oda_tablosu(oda: int) -> pd.DataFrame:
    kisi = _oku("occupant_count", oda)
    izgara = pd.MultiIndex.from_product([sorted(kisi.gun.unique()), np.arange(0, 1440.0)], names=["gun", "dk"]).to_frame(index=False)
    t = izgara.sort_values(["dk", "gun"])
    for ad, dosya in {"kisi": "occupant_count", **SENSORLER}.items():
        # Son bilinen ölçüm (sensörler değer değiştikçe gönderir); ileriye bakılmaz.
        t = pd.merge_asof(t, _oku(dosya, oda).rename(columns={"deger": ad}), on="dk", by="gun", direction="backward")
    t = t.sort_values(["gun", "dk"]).reset_index(drop=True)
    g = t.groupby("gun")
    for n in (10, 20, 30):
        t[f"co2_fark_{n}"] = g["co2"].diff(n)
    t["co2_taban_ustu"] = t["co2"] - g["co2"].cummin()
    t["sicaklik_fark_30"] = g["sicaklik"].diff(30)
    t["nem_fark_30"] = g["nem"].diff(30)
    t["isik_ort_30"] = g["isik"].transform(lambda s: s.rolling(30, min_periods=1).mean())
    t["havalandirma_ort_30"] = g["havalandirma"].transform(lambda s: s.rolling(30, min_periods=1).mean())
    # Kütle dengesi: havalandırmanın dışarı attığı CO2, içerideki kişi sayısıyla orantılıdır (dış hava ~ 420 ppm).
    t["atilan_co2"] = t["havalandirma_ort_30"] / 100 * (t["co2"] - 420).clip(lower=0)
    t["oda"], t["hacim"] = oda, ODALAR[oda][1]
    return t


def tablo(adim: int = ADIM_DK) -> pd.DataFrame:
    t = pd.concat([_oda_tablosu(o) for o in ODALAR], ignore_index=True)
    t = t[(t.dk % adim == 0) & (t.dk >= 30)]
    return t.dropna(subset=[*OZNITELIKLER, "kisi"]).reset_index(drop=True)


if __name__ == "__main__":
    t = tablo()
    print(t.shape, "satır |", t.gun.nunique(), "gün")
    print(t.groupby("oda").kisi.describe().round(2))
    print(t[OZNITELIKLER + ["kisi"]].corr(method="spearman")["kisi"].round(2).sort_values())

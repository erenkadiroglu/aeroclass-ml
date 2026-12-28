"""CESI derslik verisi: Fransa'da gerçek bir derslik, 26 Eylül 2022 - 20 Ocak 2023, 10 dakikada bir ölçüm.

6 sıcaklık/nem sensörü, dış hava, kişi sayısı (0-31) ve klima panelinden okunan açık/kapalı durumu. Kaynak ve lisans:
docs/VERI_KAYNAKLARI.md. Dosya `veri/cesi/ham.xlsx` olarak konur. Eksik ya da imkânsız değer doldurulmaz, satır atılır.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parents[1]
HAM = KOK / "veri" / "cesi" / "ham.xlsx"
SENSORLER = ["F9B", "F9D", "F94", "F96", "F98", "FA1"]
OZNITELIK = ["ic_sicaklik_C", "ic_nem_yuzde", "dis_sicaklik_C", "dis_nem_yuzde", "ic_dis_fark"]
OZNITELIK += [f"{a}_degisim_{d}" for d in ("10dk", "30dk", "60dk") for a in ("sicaklik", "nem")] + ["kisi_sayisi", "saat"]
KUME_OZNITELIK = ["ic_sicaklik_C", "ic_nem_yuzde", "dis_sicaklik_C", "sicaklik_degisim_60dk", "kisi_sayisi"]


def oku(yol: Path = HAM) -> pd.DataFrame:
    x = pd.read_excel(yol).set_index("Date_Time").rename_axis("zaman")
    c = pd.DataFrame({f"sicaklik_{s}_C": x[f"Temperature{s} (°C)"] for s in SENSORLER})
    c["ic_sicaklik_C"] = c.mean(axis=1)
    c["ic_nem_yuzde"] = x[[f"Humidity{s} (%)" for s in SENSORLER]].mean(axis=1)
    c["nem_F98_yuzde"] = x["HumidityF98 (%)"]
    c["dis_sicaklik_C"] = x["Outdoor temperature (°C)"]
    c["dis_nem_yuzde"] = x["Outdoor humidity [%]"].where(lambda n: n <= 100)
    c["kisi_sayisi"], c["klima_acik"] = x["Occupants_number"], x["HVAC state [0/1]"]
    c = c.asfreq("10min")
    c["ic_dis_fark"] = c.ic_sicaklik_C - c.dis_sicaklik_C
    for i, ad in [(1, "10dk"), (3, "30dk"), (6, "60dk")]:
        c[f"sicaklik_degisim_{ad}"], c[f"nem_degisim_{ad}"] = c.ic_sicaklik_C.diff(i), c.ic_nem_yuzde.diff(i)
    c["saat"], c["gun"] = c.index.hour + c.index.minute / 60, c.index.strftime("%Y-%m-%d")
    c["ders"] = (c.index.weekday < 5) & (c.index.hour >= 8) & (c.index.hour < 18)
    return c


def ders_satirlari(c: pd.DataFrame) -> pd.DataFrame:
    return c[c.ders].dropna()


def klima_satirlari(c: pd.DataFrame) -> pd.DataFrame:
    """Hüseyin'in eğitimindeki ayıklama: klima kaydını şüpheli bulduğu iki dönem (7-23 Kasım ve Ocak) kullanılmaz.

    Çıkarılan dönemin sonucu `degerlendir.py` içinde ayrıca ölçülür."""
    d = ders_satirlari(c)
    return d[~(((d.index >= "2022-11-07") & (d.index < "2022-11-24")) | (d.index >= "2023-01-01"))]

"""Senaryo aracının dosyalarını gerçek veriden üretir: python senaryo/hazirla.py

- `sonuclar/senaryo/araliklar.csv`: modellerin eğitildiği değer aralıkları (dışına çıkınca panel uyarır).
- `senaryolar/0*.csv`: gerçek kayıtlardan kesilmiş örnek senaryolar (CESI dersliği, SDU binası). Hiçbir değer uydurulmaz.
"""

from __future__ import annotations

import functools
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KOK / a) for a in ("sinif_durumu", "senaryo")]


@functools.cache
def sdu_tablosu() -> pd.DataFrame:
    t = importlib.util.spec_from_file_location("sdu_veri", KOK / "kisi_sayisi" / "veri.py")
    m = importlib.util.module_from_spec(t)
    t.loader.exec_module(m)
    return m.tablo()


def araliklar(c: pd.DataFrame) -> pd.DataFrame:
    from cesi import klima_satirlari

    k, sdu = klima_satirlari(c), sdu_tablosu()
    sinif, kisi = "Klima, sıcaklık sensörü ve genel durum", "Sensörden kişi sayısı"
    r = [(sinif, a, k[b]) for a, b in [("sicaklik", "ic_sicaklik_C"), ("nem", "ic_nem_yuzde"), ("dis_sicaklik", "dis_sicaklik_C"), ("dis_nem", "dis_nem_yuzde"), ("kisi", "kisi_sayisi")]]
    r += [(kisi, a, sdu[a]) for a in ("co2", "sicaklik", "nem", "isik", "havalandirma")]
    return pd.DataFrame([(m, a, np.floor(v.min()), np.ceil(v.max())) for m, a, v in r], columns=["model", "sutun", "en_az", "en_cok"])


def yaz(dosya: str, ad: str, aciklama: str, t: pd.DataFrame) -> None:
    govde = t.to_csv(sep=";", decimal=",", index=False, lineterminator="\n")
    (KOK / "senaryolar" / f"{dosya}.csv").write_text(f"# {ad}\n# {aciklama}\n{govde}", encoding="utf-8-sig")


def cesi_kes(c: pd.DataFrame, bas: str, son: str, ana: str = "F9D") -> pd.DataFrame:
    """Sıcaklıklar bizim sensörlerin adımına yuvarlanır (DS18B20 0,06 °C; DHT11 0,1 °C); yedeklerin kalıcı farkı çıkarılır."""
    s = {q: c[f"sicaklik_{q}_C"] for q in ("F9D", "F98", "F94", "F96")}
    k = c.loc[bas:son]
    r = pd.DataFrame({"saat": k.index.strftime("%H:%M"), "kisi": k.kisi_sayisi.values, "sicaklik": s[ana][k.index].round(2).values})
    for ad, q in (("sicaklik_orta", "F98"), ("sicaklik_sag", "F94")):
        r[ad] = (s[q] + (s["F9D"] - s[q]).median())[k.index].round(1).values
    return r.assign(nem=k.nem_F98_yuzde.values, dis_sicaklik=k.dis_sicaklik_C.round(1).values, dis_nem=k.dis_nem_yuzde.round(0).values)


def ornekler(c: pd.DataFrame) -> None:
    kaynak = "Gerçek kayıt: CESI dersliği, Fransa (Zenodo 10000490, CC BY 4.0)."
    yaz("01_dolu_sinif_klima_calisiyor", "Dolu sınıf, klima çalışıyor", f"{kaynak} 28 Eylül 2022. Klima panelindeki kayıt: 13.30–16.30 arası açık.", cesi_kes(c, "2022-09-28 11:30", "2022-09-28 17:50"))
    yaz("02_bos_sinif", "Boş ve soğuk sınıf", f"{kaynak} {BOS[1]}. Sınıf bütün gün boş, klima kapalı.", cesi_kes(c, f"{BOS[0]} 08:00", f"{BOS[0]} 15:00"))
    yaz("03_sensor_yanlis_yerde", "Sensör yanlış yere takılmış", f"{kaynak} {KORIDOR[1]}. Ana sıcaklık olarak koridordaki sensörün gerçek ölçümü yazıldı: sınıfı ölçmeyen bir sensörü model fark ediyor mu?", cesi_kes(c, f"{KORIDOR[0]} 08:00", f"{KORIDOR[0]} 15:00", "F96"))
    t = pd.read_csv(KOK / "sonuclar" / "kisi_sayisi" / "test_tahminleri.csv")
    d = sdu_tablosu()
    h = (t.kisi - t.tahmin).abs()[(t.oda == 1) & t.dk.between(300, 960)].groupby(t.gun).mean()
    h = h[h.index.isin(t.gun[(t.oda == 1) & (t.kisi > 10)])].sort_values()
    gun = h.index[(len(h) - 1) // 2]  # en iyi değil, hatası ortanca olan ders günü
    d = d[(d.oda == 1) & (d.gun == gun) & d.dk.between(300, 960)]
    r = pd.DataFrame({"saat": [f"{int(m) // 60:02d}:{int(m) % 60:02d}" for m in d.dk], "kisi": d.kisi.values, "co2": d.co2.round(0).values, "sicaklik": d.sicaklik.round(2).values, "nem": d.nem.round(1).values, "isik": d.isik.round(0).values, "havalandirma": d.havalandirma.round(0).values})
    yaz("04_sensorlerden_kisi_sayisi", "Kamera olmadan kişi sayısı", "Gerçek kayıt: SDU üniversite binası, Danimarka (figshare 9959417, CC0). Modelin eğitimde görmediği test günlerinden, hatası ortanca olanı. Kişi sayısı kameranın sayımıdır; model yalnızca sensörleri görür. Saatler UTC'dir.", r)



def sablon() -> None:
    """Doldurulacak boş Excel dosyası: birinci sayfa senaryo, ikinci sayfa sütunların açıklaması."""
    from openpyxl import Workbook
    from openpyxl.styles import Font
    from yorumla import SUTUNLAR

    k = Workbook()
    a, b = k.active, k.create_sheet("Sütunlar")
    a.title = "Senaryo"
    a.append(["# Senaryonun adını buraya yazın"])
    a.append(["# Açıklamasını buraya yazın: sınıfta ne oluyor?"])
    a.append(["saat", *SUTUNLAR, "not"])
    for dk in range(540, 661, 10):
        a.append([f"{dk // 60:02d}:{dk % 60:02d}"])
    b.append(["Sütun", "Ne yazılır", "Birim", "En az", "En çok"])
    for ad, (ne, birim, alt, ust) in SUTUNLAR.items():
        b.append([ad, ne, birim, alt, ust])
    b.append(["not", "O anda sınıfta ne olduğu; yorumun altında görünür", "metin"])
    b.append(["ek_...", "Yeni eklenen bir bölümün kendi sütunu, ör. ek_ses", ""])
    for hucre in [*a[3], *b[1]]:
        hucre.font = Font(bold=True)
    for sayfa, genislik in ((a, 16), (b, 34)):
        for sutun in sayfa.iter_cols(min_row=3, max_row=3):
            sayfa.column_dimensions[sutun[0].column_letter].width = genislik
    k.save(KOK / "senaryolar" / "_sablon.xlsx")


BOS, KORIDOR = ("2022-12-20", "20 Aralık 2022"), ("2022-12-05", "5 Aralık 2022")

if __name__ == "__main__":
    from cesi import oku
    from yorumla import ARALIKLAR

    c = oku()
    (KOK / "senaryolar").mkdir(exist_ok=True)
    ARALIKLAR.parent.mkdir(parents=True, exist_ok=True)
    araliklar(c).to_csv(ARALIKLAR, index=False)
    ornekler(c)
    sablon()

"""Senaryo okuma ve yorumlama: hatalı dosya anlaşılır mesaj verir, modeller yalnızca verilen ölçümle konuşur."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "senaryo"))
import yorumla as y

modelli = pytest.mark.skipif(not all((KOK / "modeller" / m).is_file() for m in ("sinif_durumu.npz", "kisi_sayisi.joblib")), reason="model dosyaları yok")
SINIF = "saat;kisi;sicaklik;sicaklik_orta;nem;dis_sicaklik;dis_nem\n"


def yaz(klasor, metin, ad="s.csv", kod="utf-8"):
    (yol := klasor / ad).write_bytes(metin.encode(kod))
    return yol


def test_turkce_ve_ingilizce_excel(tmp_path):
    a = y.oku(yaz(tmp_path, "# Ağır ders;;\n# Çok; sıcak\nsaat;sicaklik;not\n09:00;21,5;Başlangıç\n9.10;22;\n;;\n", kod="cp1254"))
    b = y.oku(yaz(tmp_path, 'saat,sicaklik,not\n09:00,21.5,"a, b"\n09:10:00,22,\n'))
    assert (a["ad"], a["aciklama"]) == ("Ağır ders", "Çok; sıcak")
    assert a["tablo"].dk.tolist() == b["tablo"].dk.tolist() == [540, 550]
    assert a["tablo"].sicaklik.tolist() == b["tablo"].sicaklik.tolist() == [21.5, 22]
    assert b["tablo"]["not"][0] == "a, b"


def test_excel_dosyasi(tmp_path):
    import datetime

    pd.DataFrame([["# Ad", None], ["saat", "sicaklik"], [datetime.time(9, 0), 21.5], ["09:10", 22]]).to_excel(yol := tmp_path / "s.xlsx", header=False, index=False)
    s = y.oku(yol)
    assert s["ad"] == "Ad" and s["tablo"][["dk", "sicaklik"]].values.tolist() == [[540, 21.5], [550, 22]]


@pytest.mark.parametrize(
    ("metin", "mesaj"),
    [
        ("saat;isi\n09:00;20\n", "bilinmeyen sütun: isi"),
        ("sicaklik;saat\n20;09:00\n", "ilk sütun"),
        ("saat;sicaklik\n09:00;yirmi\n", "sayı değil"),
        ("saat;nem\n09:00;140\n", "0 ile 100"),
        ("saat;nem\n09:10;40\n09:00;40\n", "artan sırada"),
        ("saat;nem\nsabah;40\n", "saat anlaşılmadı"),
        ("saat;nem\n", "en az bir"),
    ],
)
def test_hatali_dosya(tmp_path, metin, mesaj):
    with pytest.raises(y.SenaryoHatasi, match=mesaj):
        y.oku(yaz(tmp_path, metin))
    assert mesaj.split(":")[0] in y.hepsi(tmp_path)[0]["hata"]


def test_ara_dakikalar(tmp_path):
    d = y.dakikalik(y.oku(yaz(tmp_path, "saat;kisi;sicaklik;nem\n09:00;0;20;\n09:10;30;21;50\n"))["tablo"])
    assert d.sicaklik[545] == 20.5 and d.kisi[549] == 0 and d.kisi[550] == 30
    assert np.isnan(d.nem[545])  # ilk ölçümden öncesi uydurulmaz


@modelli
def test_kisi_sayisi_egitimle_ayni_oznitelikler():
    kayit = KOK / "sonuclar" / "kisi_sayisi" / "test_tahminleri.csv"
    d = y.yorumla(KOK / "senaryolar" / "04_sensorlerden_kisi_sayisi.csv")["anlar"]
    t = pd.read_csv(kayit).query("oda == 1")
    p = {a["dk"]: a["kisi_tahmin"] for a in d if a["kisi_tahmin"] is not None}
    en_yakin = min(np.mean([abs(g.set_index("dk").tahmin.get(dk, 1e3) - v) for dk, v in p.items()]) for _, g in t.groupby("gun"))
    assert len(p) > 40 and en_yakin < 3.5  # aynı günün kayıtlı test tahminleri (senaryo gece yarısından değil 05:00'ten başlar)


@modelli
def test_sinif_durumu_ve_ariza():
    s = y.yorumla(KOK / "senaryolar" / "01_dolu_sinif_klima_calisiyor.csv")
    k = {a["dk"]: a.get("klima") for a in s["anlar"]}
    assert k[690] is None and k[840] == "acik" and k[1050] == "kapali"
    s = y.yorumla(KOK / "senaryolar" / "03_sensor_yanlis_yerde.csv")
    bozuk = [a for a in s["anlar"] if a["ariza"] == "uyumsuz"]
    assert bozuk and all(a["klima"] is None and a["genel"] is None and "arızalı" in a["yorum"] for a in bozuk)


@modelli
def test_eksik_sutun_ve_aralik_disi(tmp_path):
    satir = "".join(f"{9 + i // 6:02d}:{i % 6}0;80;24;24;45;10;60\n" for i in range(9))
    s = y.yorumla(yaz(tmp_path, SINIF + satir))
    assert any(e.startswith("Sensörden kişi sayısı: co2") for e in s["eksik"])
    assert any("0–31 arasında" in u for u in s["uyari"])
    kisa = y.yorumla(yaz(tmp_path, SINIF + satir[:140]))
    assert not any(a["yorum"] for a in kisa["anlar"]) and any("en az 1 saat" in e for e in kisa["eksik"])


@modelli
def test_ek_bolum(tmp_path, monkeypatch):
    def tahmin(d, saat):
        return pd.DataFrame({"co2_20dk": d.co2[saat] + d.ek_x[saat], "oneri": "Pencereyi açın"}, index=saat)

    def bozuk(d, saat):
        raise ZeroDivisionError("sıfıra bölme")

    monkeypatch.setattr(y, "ekler", lambda: [("Deneme", ("co2", "ek_x"), tahmin), ("Bozuk", ("co2",), bozuk)])
    s = y.yorumla(yaz(tmp_path, "saat;co2;ek_x\n09:00;900;1\n09:10;1000;2\n"))
    assert s["anlar"][1]["ek"] == {"co2_20dk": 1002, "oneri": "Pencereyi açın"}
    assert "Bozuk: çalışmadı (ZeroDivisionError: sıfıra bölme)" in s["eksik"]


@modelli
def test_butun_ornekler_calisir():
    r = y.hepsi()
    assert len(r) >= 4 and not [s["hata"] for s in r if "hata" in s]
    json.dumps(r, allow_nan=False)
    assert not [s["dosya"] for s in r if s["dosya"].startswith("_")]


@modelli
def test_canli_kamera_senaryodaki_kisinin_yerine_gecer():
    yol, gorulen = KOK / "senaryolar" / "01_dolu_sinif_klima_calisiyor.csv", {"kisi": 3, "kamera_uykulu": 0.25}
    s = y.yorumla(yol, gorulen)
    assert {a["kisi"] for a in s["anlar"]} == {3} and s["anlar"][0]["kamera_uykulu"] == 0.25 and s["kamera"]
    assert "acik" not in {a["klima"] for a in s["anlar"]} and any("Kamerada 3 kişi" in u for u in s["uyari"])
    assert max(a["kisi"] for a in y.yorumla(yol)["anlar"]) == 31
    kayit = KOK / "senaryolar" / "04_sensorlerden_kisi_sayisi.csv"
    assert "kamera 3 kişi sayıyor" in y.yorumla(kayit, gorulen)["anlar"][20]["yorum"] and "; senaryoda " in y.yorumla(kayit)["anlar"][20]["yorum"]

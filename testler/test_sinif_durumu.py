"""Sınıf durumu modelleri: ölçüm birikimi, arıza kuralları, veritabanından geçmiş ve MQTT yayını."""

import json
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

KOK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KOK / "canli"), str(KOK / "sinif_durumu")]
import aeroclass as ac
import hava
import sinif_servis as ss
from sinif_model import MODEL_YOLU, Modeller, ariza, klima_karari, klima_satiri
from sinif_takip import ADIM_SN, Takip

model_gerek = pytest.mark.skipif(not MODEL_YOLU.is_file(), reason="modeller/sinif_durumu.npz yok")
PZT = datetime(2026, 12, 28, 10, 0).timestamp()  # hafta içi, ders saati


def doldur(t: Takip, son: float, dk: int = 80, sapma: float = 0.0, sabit: bool = False, yedek=("orta_temp", "sag_temp")) -> None:
    for i in range(dk + 1):
        z, ic = son - (dk - i) * 60, 19 + 0.045 * i + 0.02 * np.sin(i)
        t.ekle(z, "sol_room_temp", 21.0 if sabit else ic + sapma)
        t.ekle(z, "orta_hum", 48 - 0.03 * i)
        for ad in yedek:
            t.ekle(z, ad, ic + 0.05)
        for ad, v in [("kisi", 25), ("dis_sicaklik", 6), ("dis_nem", 70)]:
            t.ekle(z, ad, v)


def test_adimlar_ve_tek_bosluk():
    t = Takip()
    for adim in range(7):
        if adim != 3:
            t.ekle(adim * ADIM_SN + 5, "orta_temp", adim)
            t.ekle(adim * ADIM_SN + 9, "orta_temp", adim + 1)
    assert t.dizi("orta_temp", 6) == pytest.approx([0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5])  # tek boşluk doldurulur
    del t.adimlar[2]
    assert t.dizi("orta_temp", 6) is None  # iki boşluk doldurulmaz


def test_eksikler_ve_bayat_degerler():
    t = Takip()
    _, eksik, dolu = t.girdi(PZT)
    assert dolu == 0 and set(eksik) == {"sicaklik", "nem", "yedek_sicaklik", "kisi", "dis_sicaklik", "dis_nem"}
    doldur(t, PZT)
    assert t.girdi(PZT)[1:] == ([], 7)
    assert "kisi" in t.girdi(PZT + 31 * 60)[1]  # kişi sayısı 30 dakikadan eskiyse kullanılmaz


def test_yedek_tek_dugumle_de_calisir_ve_kalibre():
    t = Takip()
    doldur(t, PZT, sapma=0.8, yedek=("sag_temp",))
    assert t.kalibre() == {"sag_temp": pytest.approx(0.75, abs=0.01)}
    g = t.girdi(PZT)[0]
    assert g["yedek"] == pytest.approx(g["sicaklik"], abs=0.02) and g["duzen"] == "sag"
    assert Takip().kalibre() == {}


def test_klima_satiri_ve_kararsizlik():
    s = klima_satiri([1, 2, 3, 4, 5, 6, 8], [7, 6, 5, 4, 3, 2, 1], 3, 60, 20, 9.5)
    assert s == [8, 1, 3, 60, 5, 2, -1, 4, -3, 7, -6, 20, 9.5]
    assert [klima_karari(p) for p in (0.2, 0.4, 0.6, 0.7)] == ["kapali", "kararsiz", "kararsiz", "acik"]


@model_gerek
def test_ariza_kurallari():
    m, r = Modeller(), np.array([20.0, 20.1, 20.2, 20.2, 20.3, 20.4, 20.4, 20.5])
    assert all(ariza(m, r + 0.05, r, True, d) is None for d in ("", "orta", "sag"))
    assert ariza(m, r + np.r_[[0] * 7, 4], r, True) == "sicrama"
    assert ariza(m, r + np.r_[[0] * 6, 2, 2], r, True) == "uyumsuz"
    assert ariza(m, np.full(8, 20.3), r, True) is None  # sakin sınıfta değişmeyen sensör sağlamdır
    assert ariza(m, np.full(8, 20.3), np.linspace(19, 22.5, 8), True) == "sabit"


@model_gerek
def test_mesaj():
    m, t = Modeller(), Takip()
    b = ss.mesaj(m, t, PZT)
    assert not b["ready"] and b["missing"] == ["temp", "hum", "backup", "people", "weather"] and b["steps"] == {"have": 0, "need": 7}
    doldur(t, PZT)
    b = ss.mesaj(m, t, PZT)
    assert b["ready"] and b["inHours"] and b["sensor"] == {"ok": True} and b["people"] == 25
    assert b["ac"]["state"] in ("on", "off", "uncertain") and 0 <= b["ac"]["p"] <= 1 and b["room"] == "full_warming"
    t = Takip()
    doldur(t, PZT, sapma=3)
    b = ss.mesaj(m, t, PZT)
    assert b["sensor"] == {"ok": False, "fault": "mismatch"} and "ac" not in b and "room" not in b  # arızalı sensörle tahmin yok
    json.dumps(b)
    assert set(m.kume_ad) == set(ss.GENEL_ANAHTAR)


@model_gerek
def test_kendini_kalibre_eder(tmp_path):
    s = object.__new__(ss.SinifServisi)
    s.takip, s.kalibresiz, s.kalibrasyon = Takip(), ["orta_temp", "sag_temp"], tmp_path / "k" / "k.json"
    doldur(s.takip, PZT, sapma=-2, yedek=("orta_temp",))
    s._kendini_kalibre_et()  # 1 saatlik ortak ölçüm: geçici, dosyaya yazılmaz
    assert s.takip.farklar == {"orta_temp": pytest.approx(-2.05, abs=0.02)} and not s.kalibrasyon.exists()
    doldur(s.takip, PZT, dk=400, sapma=-2, yedek=("orta_temp",))
    s._kendini_kalibre_et()
    assert set(json.loads(s.kalibrasyon.read_text())) == {"orta_temp"} and s.kalibresiz == ["sag_temp"]


def test_dugum_adlari_ve_telemetri():
    assert [ss.dugum(x) for x in ("sol-01", "aeroclass-sag", "SAĞ", "orta-01", "kamera-01", "solar")] == ["sol", "sag", "sag", "orta", None, None]
    assert ss.telemetri(b'{"ic":{"sicaklik_c":21.4,"nem_yuzde":null},"dis_sicaklik_c":300}') == {"temp": 21.4}
    assert ss.telemetri(b"bozuk") == ss.telemetri(b"[1]") == ss.telemetri(b'{"ic":5}') == {}


def test_gecmis_salt_okunur(tmp_path):
    db = tmp_path / "aeroclass.db"
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE ham (ts REAL, node TEXT, temp REAL, hum REAL, room_temp REAL)")
        c.execute("CREATE TABLE kisi (ts REAL, count INTEGER)")
        for i in range(80):
            z = PZT - i * 60
            c.executemany("INSERT INTO ham VALUES (?,?,?,?,?)", [(z, "orta", 21, 45, None), (z, "sol", None, None, 21.3)])
        c.execute("INSERT INTO kisi VALUES (?,?)", (PZT - 60, 12))
    c.close()
    once = db.read_bytes()
    t = Takip()
    assert ss.gecmis_yukle(t, db, PZT) == 160
    assert t.girdi(PZT)[1] == ["dis_sicaklik", "dis_nem"] and t.son["kisi"][1] == 12
    assert db.read_bytes() == once
    assert ss.gecmis_yukle(Takip(), tmp_path / "yok.db", PZT) == 0


def test_konum_ve_ayarlar(tmp_path):
    assert hava.konum_oku("37.5847, 36.9264") == (37.6, 36.9) and hava.konum_oku("") is None
    for k in ("Ankara", "95,30"):
        with pytest.raises(SystemExit):
            hava.konum_oku(k)
    (tmp_path / ".env").write_text("SENSOR_ROOT=a/b/#\nSINIF_KONUM=37.6,36.9\n", encoding="utf-8")
    a = ac.Ayarlar.oku(tmp_path / ".env")
    assert (a.sensor_kok, a.konum, a.kayit) == ("a/b", "37.6,36.9", tmp_path / "data" / "aeroclass.db")
    (tmp_path / ".env").write_text("SENSOR_ROOT=0\n", encoding="utf-8")
    assert ac.Ayarlar.oku(tmp_path / ".env").sensor_kok == ""


@model_gerek
@pytest.mark.skipif(not shutil.which("mosquitto") and not Path("/usr/sbin/mosquitto").exists(), reason="mosquitto yok")
def test_mqtt(tmp_path, monkeypatch):
    import paho.mqtt.client as mqtt

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    (tmp_path / "m.conf").write_text(f"listener {port} 127.0.0.1\nallow_anonymous true\n")
    monkeypatch.setattr(ss, "dis_hava", lambda konum: (6.0, 70.0))
    monkeypatch.setattr(ss, "YAYIN_SN", 0.2)
    broker = subprocess.Popen([shutil.which("mosquitto") or "/usr/sbin/mosquitto", "-c", str(tmp_path / "m.conf")], stderr=subprocess.DEVNULL)
    gelen: dict[str, list] = {}
    dinle, servis = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2), None
    dinle.on_message = lambda _c, _u, m: gelen.setdefault(m.topic, []).append(json.loads(m.payload))

    def bekle(kosul):
        son = time.monotonic() + 10
        while not kosul():
            assert time.monotonic() < son, gelen
            time.sleep(0.05)

    try:
        time.sleep(0.5)
        dinle.connect("127.0.0.1", port)
        dinle.subscribe([("aeroclass/#", 0)])
        dinle.loop_start()
        ayar = ac.Ayarlar("127.0.0.1", port, "", "", False, "", "aeroclass", "sinif-101", sensor_kok="kok", konum="37.6,36.9")
        servis = ss.SinifServisi(ayar, kalibrasyon=tmp_path / "yok.json")
        konu, durum = "aeroclass/sinif-101/roomstate", "aeroclass/sinif-101/status/roomstate"
        bekle(lambda: gelen.get(durum) == [{"online": True, "fw": "aeroclass-ml-1"}] and konu in gelen)
        assert gelen[konu][-1]["ready"] is False
        doldur(servis.takip, time.time())
        dinle.publish("kok/orta-01/telemetri", json.dumps({"ic": {"sicaklik_c": 22.6, "nem_yuzde": 45.6}}))
        dinle.publish("aeroclass/sinif-101/occupancy", json.dumps({"v": 1, "count": 17}))
        bekle(lambda: gelen[konu][-1].get("people") == 17)
        assert gelen[konu][-1]["ready"] and gelen[konu][-1]["outTemp"] == 6.0
        # Gerçek sensör sonucu varken senaryo gönderilmez; yokken gider ve "scenario" alanını taşır.
        sen = {"ad": "Dolu sınıf", "kamera": True}
        an = {"dk": 840, "kisi": 4.0, "sicaklik": 25.44, "ariza": "saglam", "klima": "acik", "klima_p": 0.9, "genel": "Dolu, ılık gün", "ek": {"oneri": "Pencereyi açın"}}
        assert servis.senaryo_goster(sen, an) == "sensor" and "scenario" not in gelen[konu][-1]
        with servis.kilit:
            servis.takip = Takip()
        servis.hesapla()
        assert servis.senaryo_goster(sen, an) == "gidiyor"
        bekle(lambda: "scenario" in gelen[konu][-1])
        g = gelen[konu][-1]
        assert g["scenario"] == {"name": "Dolu sınıf", "time": "14:00", "live": True} and g["ready"] and g["people"] == 4 and g["temp"] == 25.4
        assert g["ac"]["state"] == "on" and g["room"] == "full_mild" and g["extra"] == [["oneri", "Pencereyi açın"]]
        monkeypatch.setattr(ss, "SENARYO_SN", 0)  # panel kapandı: senaryo telefonda kalmaz
        bekle(lambda: "scenario" not in gelen[konu][-1])
        servis.kapat()
        servis = None
        bekle(lambda: gelen[durum][-1] == {"online": False})
    finally:
        if servis:
            servis.kapat()
        dinle.disconnect()
        dinle.loop_stop()
        broker.terminate()
        broker.wait(5)


def test_senaryo_mesaji_eksik_modeller():
    s = {"ad": "x" * 99, "kamera": False}
    b = ss.senaryo_mesaji(s, {"dk": 545, "ariza": None, "klima": None, "ek": {}}, PZT)
    assert not b["ready"] and b["scenario"] == {"name": "x" * 60, "time": "09:05", "live": False} and "sensor" not in b
    b = ss.senaryo_mesaji(s, {"dk": 600, "ariza": "uyumsuz", "klima": None, "kisi_tahmin": 11.0}, PZT)
    assert b["ready"] and b["sensor"] == {"ok": False, "fault": "mismatch"} and b["sensorPeople"] == 11 and "ac" not in b

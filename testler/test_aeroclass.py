"""AeroClass bağlantısı: ayar okuma, sınıf özeti, yerel ağ görüntüsü ve (Mosquitto varsa) MQTT yayını."""

import json
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "canli"))
pytest.importorskip("cv2")
import aeroclass as ac

DURUMLAR = ["odaklanmış", "dikkati dağınık", "uykulu"]
IFADELER = ["mutlu", "nötr", "şaşkın", "üzgün", "kızgın", "iğrenmiş"]


def kisi(durum=None, ifade=None, yorgun=None, bekleme="", neden=""):
    return {
        "kutu": [0.1, 0.1, 0.5, 0.9],
        "yuz_kutu": None,
        "yuz": ifade is not None,
        "ifade": ifade,
        "yorgun": yorgun,
        "durum": durum,
        "neden": neden,
        "bekleme": bekleme,
    }


def test_env_ve_ayarlar(tmp_path):
    (tmp_path / "certs").mkdir()
    (tmp_path / "certs" / "ca.crt").write_text("x")
    (tmp_path / ".env").write_text(
        "# yorum\nMQTT_HOST=abc.emqxsl.com\nMQTT_PORT=8883\nMQTT_USER=vision\nMQTT_PASS='a=b#c'\nMQTT_TLS=auto\nMQTT_CA_FILE=certs/ca.crt\nROOM_ID=sinif-101\n",
        encoding="utf-8",
    )
    a = ac.Ayarlar.oku(tmp_path / ".env")
    assert (a.host, a.port, a.kullanici, a.sifre, a.tls) == (
        "abc.emqxsl.com",
        8883,
        "vision",
        "a=b#c",
        True,
    )
    assert (
        Path(a.ca) == tmp_path / "certs" / "ca.crt"
    )  # göreli yol .env'in klasörüne göre
    assert a.kok == "aeroclass/sinif-101"
    with pytest.raises(SystemExit):
        ac.Ayarlar.oku(tmp_path / "yok.env")


def test_kamera_ve_onizleme_adresi(tmp_path):
    (tmp_path / ".env").write_text(
        "RTSP_URL=rtsp://kamera:Sifre123@192.168.137.115:554/stream2\nPREVIEW_URL=http://192.168.137.1:8090/\n",
        encoding="utf-8",
    )
    a = ac.Ayarlar.oku(tmp_path / ".env")
    assert a.kamera.endswith("/stream2") and a.onizleme == "http://192.168.137.1:8090"
    # yüzler için her zaman 1080p ana akış; şifre ekrana yazılmaz
    assert ac.ana_akis(a.kamera) == "rtsp://kamera:Sifre123@192.168.137.115:554/stream1"
    assert ac.ana_akis("rtsp://k:s@h:554/stream1") == "rtsp://k:s@h:554/stream1"
    assert ac.gizle(ac.ana_akis(a.kamera)) == "rtsp://***@192.168.137.115:554/stream1"
    assert ac.gizle("0") == "0"
    # sıra: elle verilen adres, servisin PREVIEW_URL'si (bu programın portuyla), kameraya bakan arayüz
    assert (
        ac.onizleme_adresi("http://10.0.0.2:8091/", a, 8091) == "http://10.0.0.2:8091"
    )
    assert ac.onizleme_adresi("", a, 8091, a.kamera) == "http://192.168.137.1:8091"
    b = ac.Ayarlar(
        "h", 1883, "", "", False, "", "aeroclass", "sinif-101", kamera=a.kamera
    )
    adr = ac.onizleme_adresi("", b, 8091, a.kamera)
    assert adr.startswith("http://") and adr.endswith(":8091")


def test_ozet_paneldeki_hesapla_ayni():
    ifade = [0.6, 0.2, 0.1, 0.05, 0.03, 0.02]
    b = {
        "sayi": 3,
        "kisiler": [
            kisi(0, ifade, 0.2),
            kisi(1, ifade, None, "normali öğreniliyor, 40 sn", "telefon"),
            kisi(),
        ],
    }
    o = ac.ozet([ac.ornek(b)], 29.97, 1797013000.4)
    assert o["people"] == 3 and o["faces"] == 2 and o["measured"] == 2
    assert o["states"] == {"focused": 0.5, "distracted": 0.5, "sleepy": 0.0}
    assert o["expressions"]["happy"] == 0.6 and len(o["expressions"]) == 6
    assert o["fatigue"] == 0.2 and o["learning"] == {"people": 1, "seconds": 40}
    assert "reason" not in o  # iki kişi ölçülüyorsa tek bir neden yazılmaz
    assert o["fps"] == 30.0 and o["ts"] == 1797013000
    json.dumps(o)  # numpy türü kalmamalı


def test_ozet_bos_sinif_ve_tek_kisi():
    bos = ac.ozet([ac.ornek({"sayi": 0, "kisiler": []})], 30, 0)
    assert bos["people"] == 0 and not {"states", "expressions", "fatigue"} & bos.keys()
    tek = ac.ozet(
        [
            ac.ornek(
                {"sayi": 1, "kisiler": [kisi(1, [1, 0, 0, 0, 0, 0], neden="telefon")]}
            )
        ],
        30,
        0,
    )
    assert tek["reason"] == "phone"
    # Örneklerin ortalaması: biri odaklanmış, biri dağınık
    o = ac.ozet(
        [
            ac.ornek({"sayi": 1, "kisiler": [kisi(d, [1, 0, 0, 0, 0, 0])]})
            for d in (0, 1)
        ],
        30,
        0,
    )
    assert o["states"]["focused"] == 0.5


def _bos_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_onizleme_anahtarsiz_goruntu_vermez():
    o = ac.Onizleme(DURUMLAR, IFADELER, "anahtar-123456", _bos_port())
    try:
        u = f"http://127.0.0.1:{o.port}"
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(u + "/stream.mjpg?token=yanlis", timeout=5)
        assert e.value.code == 403
        assert (
            b"stream.mjpg?token=anahtar-123456"
            in urllib.request.urlopen(
                u + "/view?token=anahtar-123456", timeout=5
            ).read()
        )
        o.guncelle(
            np.full((720, 1280, 3), 90, np.uint8),
            {"kisiler": [kisi(0, [0.1, 0.7, 0.1, 0.05, 0.03, 0.02], 0.3)]},
        )
        r = urllib.request.urlopen(u + "/stream.mjpg?token=anahtar-123456", timeout=10)
        assert r.headers["Content-Type"].startswith("multipart/x-mixed-replace")
        parca = r.read(4096)
        assert b"image/jpeg" in parca and b"\xff\xd8" in parca
        r.close()
    finally:
        o.kapat()


def test_isaretle_boyut_ve_bos_kisi():
    k = ac.isaretle(
        np.zeros((1080, 1920, 3), np.uint8),
        {"kisiler": [kisi(2, [0, 0, 0, 1, 0, 0], 0.9), kisi()]},
        DURUMLAR,
        IFADELER,
        (ac._font(22, True), ac._font(17)),
    )
    assert k.shape == (540, 960, 3) and k.any()


@pytest.mark.skipif(shutil.which("mosquitto") is None, reason="Mosquitto kurulu değil")
def test_mqtt_yayini(tmp_path):
    mqtt = pytest.importorskip("paho.mqtt.client")
    port = _bos_port()
    (tmp_path / "m.conf").write_text(
        f"listener {port} 127.0.0.1\nallow_anonymous true\n"
    )
    broker = subprocess.Popen(
        ["mosquitto", "-c", str(tmp_path / "m.conf")],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    gelen: dict[str, list] = {}
    dinle = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    dinle.on_message = lambda _c, _u, m: gelen.setdefault(m.topic, []).append(
        json.loads(m.payload)
    )
    yayin = None
    try:
        time.sleep(0.5)
        dinle.connect("127.0.0.1", port)
        dinle.subscribe("aeroclass/#")
        dinle.loop_start()
        ayar = ac.Ayarlar(
            "127.0.0.1", port, "", "", False, "", "aeroclass", "sinif-101"
        )
        yayin = ac.AeroClass(
            ayar,
            DURUMLAR,
            IFADELER,
            {"kisi": "yolo26x", "duygu": "clip"},
            port=_bos_port(),
            adres="http://192.168.1.5:8091",
        )
        b = {"sayi": 1, "kisiler": [kisi(0, [0.5, 0.5, 0, 0, 0, 0], 0.1)]}
        son = time.monotonic() + 8
        while time.monotonic() < son and "aeroclass/sinif-101/analysis" not in gelen:
            yayin.guncelle(np.zeros((90, 160, 3), np.uint8), b, 30)
            time.sleep(0.1)
        durum = gelen["aeroclass/sinif-101/status/analysis"][0]
        assert (
            durum["online"]
            and durum["preview"]["url"] == "http://192.168.1.5:8091"
            and len(durum["preview"]["token"]) >= 16
        )
        assert gelen["aeroclass/sinif-101/analysis"][0]["states"]["focused"] == 1.0
        yayin.kapat()
        yayin = None
        time.sleep(0.5)
        assert gelen["aeroclass/sinif-101/status/analysis"][-1] == {"online": False}
    finally:
        if yayin:
            yayin.kapat()
        dinle.loop_stop()
        broker.terminate()

"""Panel sunucusu: kare biçimi, dosya sınırı ve yalnızca bu bilgisayardan erişim."""

import http.client
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "canli"))
from panel import Panel  # noqa: E402


@pytest.fixture
def panel():
    p = Panel(["odaklanmış", "dikkati dağınık", "uykulu"], ["nötr"], {}, port=0)
    yield p
    p.kapat()


def iste(panel, yol, host="127.0.0.1"):
    c = http.client.HTTPConnection(panel.adres.removeprefix("http://"), timeout=5)
    c.request("GET", yol, headers={"Host": host})
    y = c.getresponse()
    return y.status, y.read()


def test_kare_ve_olcum_birlikte_gelir(panel):
    panel.guncelle(np.zeros((720, 1920, 3), np.uint8), {"sayi": 3, "kisiler": []})
    kod, v = iste(panel, "/kare?son=0")
    n = int.from_bytes(v[:4], "big")
    bilgi, resim = json.loads(v[4 : 4 + n]), cv2.imdecode(np.frombuffer(v[4 + n :], np.uint8), 1)
    assert (kod, bilgi["sayi"], bilgi["no"], resim.shape[1]) == (200, 3, 1, 1280)


def test_disaridan_ve_klasor_disina_erisilemez(panel):
    assert iste(panel, "/kare", host="kotu.site")[0] == 403
    assert iste(panel, "/../panel.py")[0] == 404
    assert iste(panel, "/")[0] == 200


def test_durum_orani_yalnizca_olculen_kisilerden():
    k = [{"kisi": 4, "yuz": 3, "durum": [1, 1, 0], "yorgun": [0.2]}, {"kisi": 4, "yuz": 3, "durum": [2, 0, 0], "yorgun": []}]
    o = Panel._topla(k)
    assert o["durum"] == [0.75, 0.25, 0.0] and o["yorgun"] == 0.2


def test_sinif_durumu(panel):
    assert json.loads(iste(panel, "/sinif")[1]) is None  # sensör servisi yok
    panel.sinif = lambda: {"ready": False}
    assert json.loads(iste(panel, "/sinif")[1]) == {"ready": False}
    g = json.loads(iste(panel, "/sinif-gunler")[1])
    assert {s["klima"] for s in g} == {0, 1} and all(0 <= s["olasilik"] <= 1 for s in g)
    s = json.loads(iste(panel, "/sonuclar")[1])
    assert s["klima"] and s["ariza"]


def test_kamera_ozeti_ve_senaryo(panel):
    assert panel.kamera_ozeti() is None  # kamera henüz ölçmedi
    panel.gecmis.append({"z": time.time(), "kisi": 4, "durum": [0.5, 0.25, 0.25], "yorgun": 0.3})
    assert panel.kamera_ozeti() == {"kisi": 4, "kamera_odaklanmis": 0.5, "kamera_dikkati_daginik": 0.25, "kamera_uykulu": 0.25, "kamera_yorgunluk": 0.3}
    ad = json.loads(iste(panel, "/senaryolar")[1])[0]["dosya"]
    if "anlar" in (s := json.loads(iste(panel, f"/senaryolar?dosya={ad}")[1])) and "kisi" in s["girdiler"]:
        assert {a["kisi"] for a in s["anlar"]} == {4}
        assert {a["kisi"] for a in json.loads(iste(panel, f"/senaryolar?dosya={ad}&kisi=senaryo")[1])["anlar"]} != {4}
    assert json.loads(iste(panel, "/senaryolar?dosya=../README.md")[1]) is None
    panel.gecmis[-1]["z"] -= 60
    assert panel.kamera_ozeti() is None  # kamera durdu: eski sayı kullanılmaz


def test_senaryo_ani_telefona(panel):
    ad, giden = "02_bos_sinif.csv", []
    assert json.loads(iste(panel, f"/senaryo-an?dosya={ad}&kisi=senaryo&dk=600")[1]) == {"telefon": "kapali"}
    panel.senaryo_goster = lambda s, an: giden.append((s["dosya"], an["dk"])) or "gidiyor"
    assert json.loads(iste(panel, f"/senaryo-an?dosya={ad}&kisi=senaryo&dk=600")[1]) == {"telefon": "gidiyor"}
    for u in (f"/senaryo-an?dosya={ad}&dk=601", "/senaryo-an?dosya=yok.csv&dk=600", "/senaryo-an"):
        assert json.loads(iste(panel, u)[1]) == {"telefon": "kapali"}
    assert giden == [(ad, 600)]
    c = http.client.HTTPConnection(panel.adres.removeprefix("http://"), timeout=5)
    c.request("GET", f"/senaryo-an?dosya={ad}&dk=600", headers={"Sec-Fetch-Site": "cross-site"})
    assert c.getresponse().status == 403

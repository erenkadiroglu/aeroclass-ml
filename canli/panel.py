"""Tarayıcı paneli. Yalnızca bu bilgisayardan açılır (127.0.0.1); görüntü ağa çıkmaz, diske yazılmaz.

Her kare, ölçümleriyle birlikte tek yanıtta gider; böylece kutular görüntüyle hep aynı ana aittir.
"""

from __future__ import annotations

import csv
import json
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

KOK = Path(__file__).resolve().parents[1]
ARAYUZ = Path(__file__).resolve().parent / "arayuz"
TUR = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".woff2": "font/woff2"}
ADIM_SN = 5  # grafikte bir nokta
SAKLA_SN = 3 * 3600


def _tablo(yol: Path) -> list[dict]:
    if not yol.exists():
        return []
    with yol.open(encoding="utf-8") as f:
        return [{k: _sayi(v) for k, v in s.items()} for s in csv.DictReader(f)]


def _sayi(v: str) -> float | str:
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def sonuclar() -> dict:
    """Modeller sekmesi: sonuclar/ altındaki tablolar olduğu gibi okunur, panelde sayı elle yazılmaz."""
    s = KOK / "sonuclar"
    return {
        "duygu": _tablo(s / "duygu" / "geleneksel.csv") + _tablo(s / "duygu" / "derin.csv"),
        "duygu_birlesik": _tablo(s / "duygu" / "birlestirme.csv"),
        "duygu_secilen": _tablo(s / "duygu" / "cozunurluk_secilen.csv"),
        "yorgunluk": _tablo(s / "yorgunluk" / "modeller.csv"),
        "yorgunluk_secilen": _tablo(s / "yorgunluk" / "secilen.csv"),
        "dikkat": _tablo(s / "dikkat" / "modeller.csv"),
        "dikkat_secilen": _tablo(s / "dikkat" / "secilen.csv"),
        "kisi_sayisi": _tablo(s / "kisi_sayisi" / "modeller.csv"),
        "yolo": _tablo(s / "canli" / "yolo.csv"),
        "klima": _tablo(s / "sinif_durumu" / "klima.csv"),
        "ariza": _tablo(s / "sinif_durumu" / "ariza.csv"),
    }


def senaryolar(dosya: str = "", kamera: dict | None = None) -> list[dict] | dict | None:
    """Sınıf ortamı senaryoları ve modellerin yorumu (senaryo/yorumla.py). dosya verilirse yalnızca o senaryo, canlı kameranın
    özetiyle birlikte yorumlanır."""
    if (y := str(KOK / "senaryo")) not in sys.path:
        sys.path.append(y)
    from yorumla import hepsi, yorumla

    if not dosya:
        return hepsi()
    s = next((s for s in hepsi() if s["dosya"] == dosya), None)  # yalnızca klasördeki dosyalar açılır
    return yorumla(KOK / "senaryolar" / dosya, kamera) if s and kamera and "hata" not in s else s


class Panel:
    def __init__(self, durumlar: list[str], ifadeler: list[str], modeller: dict[str, str], port: int = 8765, kamera: bool = True) -> None:
        self.sabit = {"kamera": kamera, "durumlar": durumlar, "ifadeler": ifadeler, "modeller": modeller}
        self.sinif = lambda: None  # sensörlerden klima, sensör arızası ve genel durum (sinif_servis.py); servis yoksa boş
        self.senaryo_goster = lambda _senaryo, _an: "kapali"  # senaryonun o anını mobil uygulamaya gönderir (sinif_servis.py)
        self.kilit, self.yeni = threading.Lock(), threading.Condition()
        self.kare: np.ndarray | None = None
        self.no, self.bilgi, self.kod = 0, {}, (0, b"")
        self.gecmis: deque = deque(maxlen=SAKLA_SN // ADIM_SN)
        self.birikim: list[dict] = []
        self.basla = self.son_ornek = self.son_adim = time.monotonic()
        panel = self

        class Istek(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_: object) -> None:
                pass

            def do_GET(self) -> None:
                panel._yanitla(self)

        class Sunucu(ThreadingHTTPServer):
            daemon_threads = True

        self.sunucu = Sunucu(("127.0.0.1", port), Istek)
        self.adres = f"http://127.0.0.1:{self.sunucu.server_address[1]}"
        threading.Thread(target=self.sunucu.serve_forever, daemon=True).start()

    # --- analiz tarafı ---
    def guncelle(self, kare: np.ndarray, bilgi: dict) -> None:
        with self.yeni:
            self.kare, self.bilgi, self.no = kare, bilgi, self.no + 1
            self.yeni.notify_all()
        t = time.monotonic()
        if t - self.son_ornek >= 1:
            self.son_ornek = t
            self.birikim.append(self._ornek(bilgi))
        if t - self.son_adim >= ADIM_SN and self.birikim:
            self.son_adim = t
            self.gecmis.append(self._topla(self.birikim))
            self.birikim = []

    def _ornek(self, b: dict) -> dict:
        k = b["kisiler"]
        return {
            "kisi": b["sayi"],
            "yuz": sum(x["yuz"] for x in k),
            "durum": [sum(x["durum"] == i for x in k) for i in range(len(self.sabit["durumlar"]))],
            "yorgun": [x["yorgun"] for x in k if x["yorgun"] is not None],
        }

    @staticmethod
    def _topla(o: list[dict]) -> dict:
        durum, yorgun = np.sum([x["durum"] for x in o], axis=0), [y for x in o for y in x["yorgun"]]
        return {
            "z": int(time.time()),
            "kisi": int(np.median([x["kisi"] for x in o])),
            "durum": (durum / durum.sum()).round(3).tolist() if durum.sum() else None,
            "yorgun": round(float(np.mean(yorgun)), 3) if yorgun else None,
        }

    def kamera_ozeti(self) -> dict | None:
        """Senaryo modellerine giden canlı özet: son 5 saniyenin kişi sayısı ve durum payları. Kamera yoksa ya da durduysa boş."""
        if not self.gecmis or time.time() - self.gecmis[-1]["z"] > 4 * ADIM_SN:
            return None
        g = self.gecmis[-1]
        r = {"kisi": g["kisi"]} | dict(zip(("kamera_odaklanmis", "kamera_dikkati_daginik", "kamera_uykulu"), g["durum"] or (), strict=False))
        return r | ({"kamera_yorgunluk": g["yorgun"]} if g["yorgun"] is not None else {})

    def kapat(self) -> None:
        self.sunucu.shutdown()

    # --- tarayıcı tarafı ---
    def _yanitla(self, i: BaseHTTPRequestHandler) -> None:
        # Başka bir sitenin bu adrese yönlendirilip görüntüyü okumasını engeller.
        if i.headers.get("Host", "").split(":")[0] not in ("127.0.0.1", "localhost"):
            return self._gonder(i, 403, "text/plain", b"")
        u = urlparse(i.path)
        try:
            if u.path == "/kare":
                son = parse_qs(u.query).get("son", ["0"])[0]
                return self._kare(i, int(son) if son.isdigit() else 0)
            if u.path == "/sabit":
                return self._json(i, self.sabit | {"gecen": time.monotonic() - self.basla})
            if u.path == "/gecmis":
                return self._json(i, list(self.gecmis))
            if u.path == "/sonuclar":
                return self._json(i, sonuclar())
            if u.path == "/sensor":
                return self._json(i, _tablo(KOK / "sonuclar" / "kisi_sayisi" / "test_tahminleri.csv"))
            if u.path == "/sinif":
                return self._json(i, self.sinif())
            if u.path == "/sinif-gunler":
                return self._json(i, _tablo(KOK / "sonuclar" / "sinif_durumu" / "klima_gunler.csv"))
            if u.path == "/senaryolar":
                q = parse_qs(u.query)
                return self._json(i, senaryolar(q.get("dosya", [""])[0], None if q.get("kisi") == ["senaryo"] else self.kamera_ozeti()))
            if u.path == "/senaryo-an":  # paneldeki an telefonda da görünsün; yalnızca panelin kendisi isteyebilir
                if i.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin":
                    return self._gonder(i, 403, "text/plain", b"")
                q = {k: v[0] for k, v in parse_qs(u.query).items()}
                s = senaryolar(q.get("dosya", ""), None if q.get("kisi") == "senaryo" else self.kamera_ozeti()) if q.get("dosya") else None
                an = next((a for a in s.get("anlar", []) if str(a["dk"]) == q.get("dk")), None) if s else None
                return self._json(i, {"telefon": self.senaryo_goster(s, an) if an else "kapali"})
            yol = (ARAYUZ / (u.path.lstrip("/") or "index.html")).resolve()
            if ARAYUZ not in yol.parents or yol.suffix not in TUR or not yol.is_file():
                return self._gonder(i, 404, "text/plain", b"")
            self._gonder(i, 200, TUR[yol.suffix], yol.read_bytes())
        except (ConnectionError, TimeoutError):
            pass  # sekme kapandı

    def _kare(self, i: BaseHTTPRequestHandler, son: int) -> None:
        """Yeni kare gelene kadar bekler. Yanıt: 4 bayt ölçüm uzunluğu + ölçümler (JSON) + JPEG."""
        with self.yeni:
            self.yeni.wait_for(lambda: self.no != son and self.kare is not None, timeout=2)
            if self.no == son or self.kare is None:
                return self._gonder(i, 204, "text/plain", b"")
            kare, bilgi, no = self.kare, self.bilgi, self.no
        with self.kilit:  # iki sekme açıksa aynı kare bir kez sıkıştırılır
            if self.kod[0] != no:
                o = min(1.0, 1280 / kare.shape[1])
                k = cv2.resize(kare, None, fx=o, fy=o, interpolation=cv2.INTER_AREA) if o < 1 else kare
                self.kod = (no, cv2.imencode(".jpg", k, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes())
            jpg = self.kod[1]
        b = json.dumps(bilgi | {"no": no}, ensure_ascii=False).encode()
        self._gonder(i, 200, "application/octet-stream", len(b).to_bytes(4, "big") + b + jpg)

    def _json(self, i: BaseHTTPRequestHandler, v: object) -> None:
        self._gonder(i, 200, "application/json; charset=utf-8", json.dumps(v, ensure_ascii=False).encode())

    @staticmethod
    def _gonder(i: BaseHTTPRequestHandler, kod: int, tur: str, govde: bytes) -> None:
        i.send_response(kod)
        i.send_header("Content-Type", tur)
        i.send_header("Content-Length", str(len(govde)))
        i.send_header("Cache-Control", "no-store")
        i.end_headers()
        i.wfile.write(govde)

"""AeroClass mobil uygulamasına bağlantı: sınıfın durumu MQTT ile, canlı görüntü yalnızca yerel ağdan.

    python canli/calistir.py --aeroclass D:\\AeroClass-main\\vision\\.env            # Tapo C200
    python canli/calistir.py --kaynak 0 --aeroclass D:\\AeroClass-main\\vision\\.env # bilgisayarın kamerası

AeroClass'ın kişi sayım servisi hangi broker'a (EMQX Cloud) ve hangi kameraya bağlanıyorsa bu program da oraya
bağlanır; ayarlar o servisin `.env` dosyasından okunur, şifreler ikinci bir yere yazılmaz. Kameradan her zaman 1080p
ana akış (`stream1`) alınır: yüzler uzaktan ancak bu çözünürlükte okunur. Servis `stream2` ile sayabilir; iki program
aynı kameradan iki ayrı akış çeker. İki şey gider:

- `<önek>/<sınıf>/analysis`: iki saniyede bir sınıfın özeti (kişi, yüzü okunan, durum payları, altı ifade,
  yorgunluk). Yalnızca sayılardır; görüntü, yüz ya da kişiye ait bir kimlik içermez.
- `<önek>/<sınıf>/status/analysis` (retained): program açık mı, hangi modeller, canlı görüntünün yerel adresi ve
  erişim anahtarı. Program beklenmedik kapanırsa broker `{"online": false}` yayımlar (LWT).

Canlı görüntü broker'a ve buluta gitmez: telefon aynı Wi-Fi'deyse görüntüyü bu bilgisayardan, anahtarla çeker
(AeroClass kişi sayım servisinin önizlemesiyle aynı yol). Kareler yalnızca biri izlerken çizilir ve diske yazılmaz.
Biçim: AeroClass deposunda docs/MQTT_SOZLESMESI.md, "Kamera analizi".
"""

from __future__ import annotations

import hmac
import html
import json
import secrets
import socket
import threading
import time
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

import cv2
import numpy as np

SURUM = 1
YAYIN_SN = 2.0  # özet bu aralıkla gider; içindeki örneklerin ortalamasıdır
ORNEK_SN = 0.5
# Uygulamadaki sabit anahtarlar; sıra calistir.DURUMLAR ve duygu_modeli.GRUP_ADLARI ile aynıdır.
DURUM_ANAHTAR = ["focused", "distracted", "sleepy"]
IFADE_ANAHTAR = ["happy", "neutral", "surprised", "sad", "angry", "disgusted"]
NEDEN_ANAHTAR = {
    "telefon": "phone",
    "başka yöne bakıyor": "looking_away",
    "hareket örüntüsü": "movement",
    "göz ve yüz ölçümleri": "eyes",
}
ONIZLEME_PORT = 8091  # kişi sayım servisi 8090'ı kullanır
EN_W, EN_H = 960, 540
EN_COK_IZLEYICI = 3
SINIR = "aeroclassml"
RENK = [
    (142, 197, 232),
    (232, 176, 126),
    (198, 166, 240),
]  # odaklanmış, dikkati dağınık, uykulu: uygulamadaki çubuklarla aynı
OLCULUYOR = (220, 230, 224)


# --------------------------------------------------------------------------------------------- ayarlar
def env_oku(yol: Path) -> dict[str, str]:
    """`.env` dosyası: ANAHTAR=değer satırları; # ile başlayanlar ve boş satırlar atlanır."""
    d = {}
    for satir in yol.read_text(encoding="utf-8-sig").splitlines():
        satir = satir.strip()
        if not satir or satir.startswith("#") or "=" not in satir:
            continue
        k, v = satir.split("=", 1)
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
            v = v[1:-1]
        d[k.strip()] = v
    return d


@dataclass
class Ayarlar:
    host: str
    port: int
    kullanici: str
    sifre: str
    tls: bool
    ca: str
    onek: str
    sinif: str
    kamera: str = ""  # RTSP_URL: kişi sayım servisinin kamerası
    onizleme: str = ""  # PREVIEW_URL: servisin görüntüsü için elle yazılmış adres (telefonun eriştiği)
    sensor_kok: str = "aeroforge/aeroclass/d101"  # SENSOR_ROOT: ESP32 düğümlerinin başlık kökü ("" = kapalı)
    kayit: Path | None = None  # RECORD_DB: kayıt servisinin veritabanı (sinif_durumu geçmişi buradan okur)
    konum: str = ""  # SINIF_KONUM: "enlem,boylam"; dış hava için (sinif_durumu/hava.py)

    @property
    def kok(self) -> str:
        return f"{self.onek.rstrip('/')}/{self.sinif}"

    @classmethod
    def oku(cls, yol: Path) -> Ayarlar:
        """AeroClass kişi sayım servisinin `.env` dosyası (vision/.env). Göreli CA yolu o klasöre göredir."""
        yol = Path(yol)
        if not yol.is_file():
            raise SystemExit(f"AeroClass ayar dosyası bulunamadı: {yol}")
        e = env_oku(yol)
        port = int(float(e.get("MQTT_PORT") or 1883))
        tls = e.get("MQTT_TLS", "auto").lower()
        ca = e.get("MQTT_CA_FILE", "")
        if ca and not Path(ca).is_absolute():
            ca = str(yol.parent / ca)
        if ca and not Path(ca).is_file():
            raise SystemExit(f"MQTT_CA_FILE bulunamadı: {ca}")
        return cls(
            host=e.get("MQTT_HOST") or "localhost",
            port=port,
            kullanici=e.get("MQTT_USER", ""),
            sifre=e.get("MQTT_PASS", ""),
            tls=port == 8883 if tls == "auto" else tls == "1",
            ca=ca,
            onek=e.get("MQTT_PREFIX") or "aeroclass",
            sinif=e.get("ROOM_ID") or "sinif-101",
            kamera=e.get("RTSP_URL", ""),
            onizleme=e.get("PREVIEW_URL", "").rstrip("/"),
            sensor_kok=""
            if (k := e.get("SENSOR_ROOT") or cls.sensor_kok) in ("0", "-")
            else k.removesuffix("#").rstrip("/"),
            kayit=yol.parent / (e.get("RECORD_DB") or "data/aeroclass.db"),
            konum=e.get("SINIF_KONUM", ""),
        )


def ana_akis(url: str) -> str:
    """Tapo'nun alt akışı (`stream2`, 720p) yerine ana akış (`stream1`, 1080p): yüzler uzaktan okunabilsin."""
    return (
        url[: -len("stream2")] + "stream1" if url.rstrip().endswith("/stream2") else url
    )


def gizle(url: str) -> str:
    """Ekrana yazmak için: kamera hesabının adı ve şifresi gizlenir."""
    u = urlsplit(url)
    return (
        url
        if u.password is None and u.username is None
        else u._replace(netloc=f"***@{u.netloc.rsplit('@', 1)[1]}").geturl()
    )


def onizleme_adresi(adres: str, ayar: Ayarlar, port: int, kamera: str = "") -> str:
    """Telefonun canlı görüntüyü çekeceği adres. Sıra: --aeroclass-adres; servisin PREVIEW_URL'si (aynı bilgisayar,
    bu programın portu); kameraya bakan ağ arayüzü (telefon kamerayla aynı ağdadır, ör. dizüstünün etkin noktası
    192.168.137.1); internete çıkan arayüz."""
    if adres:
        return adres.rstrip("/")
    if ayar.onizleme and (h := urlsplit(ayar.onizleme).hostname):
        return f"http://{h}:{port}"
    h = urlsplit(kamera).hostname if "://" in kamera else None
    ip = (yerel_ip(h) if h else None) or yerel_ip()
    return f"http://{ip}:{port}" if ip else ""


def yerel_ip(hedef: str = "8.8.8.8") -> str | None:
    """Bilgisayarın `hedef`e giden ağ arayüzündeki adresi (varsayılan: internete çıkan). Paket gönderilmez."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((hedef, 80))
        ip = s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()
    return None if ip.startswith(("0.", "127.")) else ip


# --------------------------------------------------------------------------------------------- özet
def ornek(bilgi: dict) -> dict:
    """Bir karenin sınıf özeti; paneldeki sağ sütunla aynı hesap (canli/arayuz/panel.js, ozetle)."""
    k = bilgi["kisiler"]
    yuz = [x for x in k if x["yuz"]]
    olcum = [x for x in k if x["durum"] is not None]
    yor = [x["yorgun"] for x in yuz if x["yorgun"] is not None]
    ogren = [
        int(x["bekleme"].rsplit(", ", 1)[1].split()[0])
        for x in yuz
        if x["bekleme"].startswith("normali")
    ]
    return {
        "kisi": bilgi["sayi"],
        "yuz": len(yuz),
        "olcum": len(olcum),
        "durum": np.bincount([x["durum"] for x in olcum], minlength=len(DURUM_ANAHTAR))
        / len(olcum)
        if olcum
        else None,
        "ifade": np.mean([x["ifade"] for x in yuz], axis=0) if yuz else None,
        "yorgun": float(np.mean(yor)) if yor else None,
        "ogren": ogren,
        "los": sum(x["bekleme"].startswith("ışık") for x in yuz),
        "neden": olcum[0]["neden"] if len(olcum) == 1 else "",
    }


def ozet(ornekler: list[dict], fps: float, t: float) -> dict:
    """Son örneklerin ortalaması. Kişi sayısı medyandır; oranlar yalnızca ölçüm olan örneklerden."""
    son = ornekler[-1]
    o = {
        "v": SURUM,
        "ts": int(t),
        "people": int(np.median([x["kisi"] for x in ornekler])),
        "faces": son["yuz"],
        "measured": son["olcum"],
    }
    durum = [x["durum"] for x in ornekler if x["durum"] is not None]
    if durum:
        o["states"] = dict(
            zip(DURUM_ANAHTAR, np.mean(durum, axis=0).round(3).tolist(), strict=True)
        )
    ifade = [x["ifade"] for x in ornekler if x["ifade"] is not None]
    if ifade:
        o["expressions"] = dict(
            zip(IFADE_ANAHTAR, np.mean(ifade, axis=0).round(3).tolist(), strict=True)
        )
    yorgun = [x["yorgun"] for x in ornekler if x["yorgun"] is not None]
    if yorgun:
        o["fatigue"] = round(float(np.mean(yorgun)), 3)
    if son["ogren"]:
        o["learning"] = {"people": len(son["ogren"]), "seconds": min(son["ogren"])}
    if son["los"]:
        o["lowLight"] = son["los"]
    if son["neden"] in NEDEN_ANAHTAR:
        o["reason"] = NEDEN_ANAHTAR[son["neden"]]
    o["fps"] = round(fps, 1)
    return o


# --------------------------------------------------------------------------------------------- görüntü
def _font(boyut: int, kalin: bool = False):
    from matplotlib import font_manager
    from PIL import ImageFont

    return ImageFont.truetype(
        font_manager.findfont(
            font_manager.FontProperties(
                family="DejaVu Sans", weight="bold" if kalin else "normal"
            )
        ),
        boyut,
    )


def _sigdir(c, yazi: str, font, genislik: float) -> str:
    """Yazı genişliği aşıyorsa sonu "…" ile kısaltılır."""
    if not yazi or c.textlength(yazi, font=font) <= genislik:
        return yazi
    while len(yazi) > 1 and c.textlength(yazi + "…", font=font) > genislik:
        yazi = yazi[:-1]
    return yazi.rstrip(" ·") + "…"


def isaretle(
    kare: np.ndarray,
    bilgi: dict,
    durumlar: list[str],
    ifadeler: list[str],
    fontlar: tuple,
) -> np.ndarray:
    """Telefona giden kare: kişi köşeleri durum renginde, altında durum ve ifade (paneldeki çizimin aynısı)."""
    from PIL import Image, ImageDraw

    o = min(1.0, EN_W / kare.shape[1], EN_H / kare.shape[0])
    k = (
        cv2.resize(kare, None, fx=o, fy=o, interpolation=cv2.INTER_AREA)
        if o < 1
        else kare
    )
    H, W = k.shape[:2]
    g = Image.fromarray(cv2.cvtColor(k, cv2.COLOR_BGR2RGB)).convert("RGBA")
    ust = Image.new("RGBA", g.size, (0, 0, 0, 0))
    c = ImageDraw.Draw(ust)
    buyuk, kucuk = fontlar
    for x in bilgi["kisiler"]:
        a, b, s, d = (np.array(x["kutu"]) * [W, H, W, H]).tolist()
        r = OLCULUYOR if x["durum"] is None else RENK[x["durum"]]
        uz = min(26, (s - a) / 4, (d - b) / 4)
        for X, Y, dx, dy in (
            (a, b, 1, 1),
            (s, b, -1, 1),
            (a, d, 1, -1),
            (s, d, -1, -1),
        ):
            c.line(
                [(X + dx * uz, Y), (X, Y), (X, Y + dy * uz)],
                fill=r,
                width=5,
                joint="curve",
            )
        ad = (
            durumlar[x["durum"]]
            if x["durum"] is not None
            else "ölçülüyor"
            if x["yuz"]
            else "yüz okunamıyor"
        )
        ad = ad[:1].upper() + ad[1:]
        m = int(np.argmax(x["ifade"])) if x["ifade"] else -1
        ek = (
            x["neden"]
            if x["neden"] and x["durum"] == 1
            else f"yorgunluk %{round(100 * x['yorgun'])}"
            if x["yorgun"] is not None
            else x["bekleme"]
        )
        alt = " · ".join(filter(None, [ifadeler[m] if m >= 0 else "", ek]))
        # Telefonda görüntü yaklaşık üçte bir boyutta görünür; yazılar bu yüzden bilgisayardaki panelden büyüktür.
        # Yan yana oturanların etiketleri üst üste binmesin: ikinci satır kişinin kutusuna sığacak kadar kısalır.
        # Durum adı hep tam yazılır.
        alt = _sigdir(c, alt, kucuk, max(s - a - 54, c.textlength(ad, font=buyuk)))
        w = (
            max(
                c.textlength(ad, font=buyuk),
                c.textlength(alt, font=kucuk) if alt else 0,
            )
            + 54
        )
        h = 80 if alt else 48
        lx, ly = max(4, min(a + 6, W - w - 4)), max(4, min(d - h - 6, H - h - 4))
        c.rounded_rectangle((lx, ly, lx + w, ly + h), 9, fill=(19, 32, 27, 225))
        c.ellipse((lx + 14, ly + 16, lx + 30, ly + 32), fill=r)
        c.text((lx + 40, ly + 7), ad, font=buyuk, fill="white")
        if alt:
            c.text((lx + 40, ly + 44), alt, font=kucuk, fill=(220, 230, 224))
    return cv2.cvtColor(
        np.asarray(Image.alpha_composite(g, ust).convert("RGB")), cv2.COLOR_RGB2BGR
    )


def mesaj_karesi(satir: str) -> np.ndarray:
    k = np.zeros((EN_H, EN_W, 3), np.uint8)
    (w, _), _ = cv2.getTextSize(satir, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
    cv2.putText(
        k,
        satir,
        ((EN_W - w) // 2, EN_H // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (200, 200, 200),
        2,
        cv2.LINE_AA,
    )
    return k


def izleme_sayfasi(anahtar: str) -> bytes:
    """Uygulamanın açtığı sayfa: siyah zemin, ekrana sığan görüntü, kopunca yeniden bağlanma."""
    t = html.escape(quote(anahtar, safe=""))
    return f"""<!doctype html>
<html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<title>AeroClass kamera analizi</title>
<style>html,body{{margin:0;height:100%;background:#000;overflow:hidden}}
img{{width:100%;height:100%;object-fit:contain;display:block}}</style></head>
<body><img id="v" alt="AeroClass kamera analizi" src="stream.mjpg?token={t}">
<script>var v=document.getElementById('v');v.onerror=function(){{setTimeout(function(){{
v.src='stream.mjpg?token={t}&r='+Date.now();}},2000);}};</script>
</body></html>""".encode()


class Onizleme:
    """Yerel ağ MJPEG sunucusu: /view, /stream.mjpg ve /health. Anahtarsız istek 403 alır."""

    def __init__(
        self,
        durumlar: list[str],
        ifadeler: list[str],
        anahtar: str,
        port: int,
        fps: float = 10.0,
    ) -> None:
        self.durumlar, self.ifadeler, self.anahtar, self.fps = (
            durumlar,
            ifadeler,
            anahtar,
            fps,
        )
        self.yeni = threading.Condition()
        self.kare: np.ndarray | None = None
        self.bilgi: dict = {"kisiler": []}
        self.no = 0
        self.dur = threading.Event()
        self.yer = threading.BoundedSemaphore(EN_COK_IZLEYICI)
        self.fontlar: tuple | None = None
        o = self

        class Istek(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_: object) -> None:
                pass

            def do_GET(self) -> None:
                o._yanitla(self)

        class Sunucu(ThreadingHTTPServer):
            daemon_threads = True

        self.sunucu = Sunucu(("0.0.0.0", port), Istek)
        self.port = self.sunucu.server_address[1]
        threading.Thread(
            target=self.sunucu.serve_forever, kwargs={"poll_interval": 0.5}, daemon=True
        ).start()

    def guncelle(self, kare: np.ndarray, bilgi: dict) -> None:
        with self.yeni:
            self.kare, self.bilgi, self.no = kare, bilgi, self.no + 1
            self.yeni.notify_all()

    def kapat(self) -> None:
        self.dur.set()
        self.sunucu.shutdown()
        self.sunucu.server_close()

    def _yanitla(self, i: BaseHTTPRequestHandler) -> None:
        u = urlsplit(i.path)
        if u.path == "/health":
            return self._gonder(i, HTTPStatus.OK, b"ok", "text/plain; charset=utf-8")
        if u.path not in ("/view", "/stream.mjpg"):
            return self._gonder(
                i, HTTPStatus.NOT_FOUND, b"", "text/plain; charset=utf-8"
            )
        verilen = parse_qs(u.query).get("token", [""])[0]
        if not hmac.compare_digest(verilen.encode(), self.anahtar.encode()):
            return self._gonder(
                i,
                HTTPStatus.FORBIDDEN,
                "Erişim anahtarı geçersiz".encode(),
                "text/plain; charset=utf-8",
            )
        if u.path == "/view":
            return self._gonder(
                i,
                HTTPStatus.OK,
                izleme_sayfasi(self.anahtar),
                "text/html; charset=utf-8",
            )
        if not self.yer.acquire(blocking=False):
            return self._gonder(
                i,
                HTTPStatus.SERVICE_UNAVAILABLE,
                "Çok fazla izleyici".encode(),
                "text/plain; charset=utf-8",
            )
        try:
            self._akis(i)
        except (ConnectionError, TimeoutError, OSError):
            pass  # telefon ekranı kapattı
        finally:
            i.close_connection = True
            self.yer.release()

    def _akis(self, i: BaseHTTPRequestHandler) -> None:
        i.send_response(HTTPStatus.OK)
        i.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={SINIR}")
        i.send_header("Cache-Control", "no-store")
        i.send_header("Connection", "close")
        i.end_headers()
        if self.fontlar is None:
            self.fontlar = (_font(30, kalin=True), _font(24))
        son, onceki = 0, 0.0
        while not self.dur.is_set():
            bekle = onceki + 1 / self.fps - time.monotonic()
            if bekle > 0 and self.dur.wait(bekle):
                break
            with self.yeni:
                self.yeni.wait_for(lambda s=son: self.no != s, timeout=1.0)
                kare, bilgi, son = self.kare, self.bilgi, self.no
            onceki = time.monotonic()
            # Görüntü gelmiyorsa da saniyede bir kare gider; bağlantı askıda kalmaz.
            g = (
                isaretle(kare, bilgi, self.durumlar, self.ifadeler, self.fontlar)
                if kare is not None
                else mesaj_karesi("Goruntu bekleniyor")
            )
            veri = cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
            i.wfile.write(
                f"--{SINIR}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(veri)}\r\n\r\n".encode()
                + veri
                + b"\r\n"
            )
            i.wfile.flush()

    @staticmethod
    def _gonder(
        i: BaseHTTPRequestHandler, kod: HTTPStatus, govde: bytes, tur: str
    ) -> None:
        i.send_response(kod)
        i.send_header("Content-Type", tur)
        i.send_header("Content-Length", str(len(govde)))
        i.send_header("Cache-Control", "no-store")
        i.send_header("X-Content-Type-Options", "nosniff")
        i.end_headers()
        i.wfile.write(govde)


# --------------------------------------------------------------------------------------------- MQTT
class AeroClass:
    """Özeti ve durumu yayımlar; canlı görüntü sunucusunu açar. Bağlantı koparsa paho kendiliğinden yeniden bağlanır."""

    def __init__(
        self,
        ayar: Ayarlar,
        durumlar: list[str],
        ifadeler: list[str],
        modeller: dict[str, str],
        port: int = ONIZLEME_PORT,
        adres: str = "",
        kamera: str = "",
    ) -> None:
        import paho.mqtt.client as mqtt

        self.ayar = ayar
        self.konu, self.durum_konusu = (
            f"{ayar.kok}/analysis",
            f"{ayar.kok}/status/analysis",
        )
        self.ornekler: list[dict] = []
        self.son_ornek = self.son_yayin = 0.0
        self.durum = {
            "online": True,
            "fw": f"aeroclass-ml-{SURUM}",
            "models": {"people": modeller["kisi"], "expression": modeller["duygu"]},
        }
        self.onizleme = None
        if port:
            anahtar = secrets.token_urlsafe(18)
            self.onizleme = Onizleme(durumlar, ifadeler, anahtar, port)
            ip = onizleme_adresi(adres, ayar, self.onizleme.port, kamera)
            if ip:
                self.durum["preview"] = {"url": ip, "token": anahtar}
            else:
                print(
                    "Uyarı: bilgisayarın yerel IP adresi bulunamadı; canlı görüntü için --aeroclass-adres http://IP:8091 yazın",
                    flush=True,
                )
        c = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id=f"aeroclass-ml-{secrets.token_hex(4)}",
        )
        if ayar.kullanici:
            c.username_pw_set(ayar.kullanici, ayar.sifre)
        if ayar.tls:
            c.tls_set(
                ca_certs=ayar.ca or None
            )  # sertifika ve sunucu adı her zaman doğrulanır
        c.will_set(self.durum_konusu, json.dumps({"online": False}), qos=1, retain=True)
        c.on_connect = self._baglandi
        c.reconnect_delay_set(1, 30)
        c.connect_async(ayar.host, ayar.port, keepalive=30)
        c.loop_start()
        self.c = c

    def _baglandi(self, c, _u, _f, kod, _p) -> None:
        if kod.is_failure:
            print(
                f"AeroClass: broker bağlantıyı reddetti ({kod}); vision/.env içindeki MQTT_USER/MQTT_PASS'ı kontrol edin",
                flush=True,
            )
            return
        c.publish(
            self.durum_konusu,
            json.dumps(self.durum, ensure_ascii=False),
            qos=1,
            retain=True,
        )
        print(
            f"AeroClass: {self.ayar.host} bağlandı, {self.konu} yayımlanıyor",
            flush=True,
        )

    def guncelle(self, kare: np.ndarray, bilgi: dict, fps: float) -> None:
        if self.onizleme:
            self.onizleme.guncelle(kare, bilgi)
        t = time.monotonic()
        if t - self.son_ornek >= ORNEK_SN:
            self.son_ornek = t
            self.ornekler.append(ornek(bilgi))
        if t - self.son_yayin >= YAYIN_SN and self.ornekler:
            self.son_yayin = t
            if self.c.is_connected():
                self.c.publish(
                    self.konu, json.dumps(ozet(self.ornekler, fps, time.time())), qos=0
                )
            self.ornekler = []

    def kapat(self) -> None:
        """Düzgün kapanışta durum `online: false` olur; uygulama "program kapalı" yazar."""
        if self.onizleme:
            self.onizleme.kapat()
        if self.c.is_connected():
            self.c.publish(
                self.durum_konusu, json.dumps({"online": False}), qos=1, retain=True
            ).wait_for_publish(3)
        self.c.disconnect()
        self.c.loop_stop()

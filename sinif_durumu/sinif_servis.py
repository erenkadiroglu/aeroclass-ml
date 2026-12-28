"""Sınıf durumu servisi: sensör düğümlerini dinler, Hüseyin'in modellerini çalıştırır, sonucu AeroClass'a yayımlar.

Kamera programı AeroClass'a bağlıyken bunu kendiliğinden başlatır (`canli/calistir.py --aeroclass …`). Kamerasız, tek
başına çalıştırmak ve sensör farkını ölçmek için:

    python sinif_durumu/sinif_servis.py --aeroclass D:\\AeroClass-main\\vision\\.env
    python sinif_durumu/sinif_servis.py --aeroclass D:\\AeroClass-main\\vision\\.env --kalibre

Modeller 70 dakikalık geçmiş ister. AeroClass kayıt servisinin veritabanı varsa geçmiş oradan okunur (yalnızca okuma) ve
sonuç hemen gelir. Başlıklar: `<önek>/<sınıf>/roomstate` ve retained `status/roomstate`; biçim AeroClass deposunda
docs/MQTT_SOZLESMESI.md, "Sınıf durumu".
"""

from __future__ import annotations

import argparse
import json
import math
import re
import secrets
import sqlite3
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KOK / "canli"), str(KOK / "sinif_durumu")]
from aeroclass import Ayarlar
from hava import dis_hava, konum_oku
from sinif_model import MODEL_YOLU, Modeller, sinif_durumu
from sinif_takip import ADIM_SAYISI, ADIM_SN, KALIBRE_KALICI, SAKLA_SN, YEDEKLER, Takip

YAYIN_SN, HAVA_SN = 30, 900
SENARYO_SN = 120  # panelden bu süre haber gelmezse senaryo telefondan kalkar
KALIBRASYON = KOK / "veri" / "canli" / "sinif_kalibrasyon.json"
GENEL_ANAHTAR = {
    "Dolu, hızla ısınan": "full_warming",
    "Dolu, ılık gün": "full_mild",
    "Dolu, serin gün": "full_cool",
    "Boş, ılık gün": "empty_mild",
    "Boş, serin gün": "empty_cool",
    "Boş ve soğuk": "empty_cold",
    "Boş, soğuyan kış günü": "empty_cooling",
}
KLIMA_ANAHTAR = {"acik": "on", "kapali": "off", "kararsiz": "uncertain"}
ARIZA_ANAHTAR = {"sicrama": "jump", "sabit": "stuck", "uyumsuz": "mismatch"}
EKSIK_ANAHTAR = {"sicaklik": "temp", "nem": "hum", "yedek_sicaklik": "backup", "kisi": "people", "dis_sicaklik": "weather", "dis_nem": "weather"}


def dugum(ad: str) -> str | None:
    """`sol-01`, `aeroclass-sag` → sol, sag (AeroClass vision/fwparse.py ile aynı adlar)."""
    m = re.match(r"^(?:aeroclass[-_ ]?)?(sol|orta|sag|sağ)(?![a-z])", ad.lower())
    return m[1].replace("ğ", "g") if m else None


def _sayi(v, alt: float, ust: float) -> float | None:
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) and alt <= v <= ust else None


def telemetri(ham: bytes) -> dict[str, float]:
    """Düğüm mesajındaki sıcaklık ve nem. Bozuk ya da imkânsız alan yok sayılır."""
    try:
        d = json.loads(ham)
    except (ValueError, UnicodeDecodeError):
        return {}
    if not isinstance(d, dict):
        return {}
    ic = d.get("ic") if isinstance(d.get("ic"), dict) else {}
    s = {"temp": _sayi(ic.get("sicaklik_c"), -20, 60), "hum": _sayi(ic.get("nem_yuzde"), 0, 100), "room_temp": _sayi(d.get("dis_sicaklik_c"), -20, 60)}
    return {k: v for k, v in s.items() if v is not None}


def gecmis_yukle(takip: Takip, db: Path, simdi: float, sure: float = SAKLA_SN) -> int:
    """AeroClass kayıt servisinin veritabanından son ölçümler. Dosya salt okunur açılır; yoksa 0."""
    if not db.is_file():
        return 0
    n = 0
    try:
        with sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True, timeout=5) as c:
            for t, dg, sic, nem, oda in c.execute("SELECT ts, node, temp, hum, room_temp FROM ham WHERE ts >= ? AND ts <= ? ORDER BY ts", (simdi - sure, simdi)):
                for ad, v in [("temp", sic), ("hum", nem), ("room_temp", oda)]:
                    takip.ekle(t, f"{dg}_{ad}", v)
                n += 1
            for t, k in c.execute("SELECT ts, count FROM kisi WHERE ts >= ? AND ts <= ? ORDER BY ts DESC LIMIT 1", (simdi - sure, simdi)):
                takip.ekle(t, "kisi", k)
        c.close()
    except sqlite3.Error as e:
        print(f"Sınıf durumu: kayıt veritabanı okunamadı ({e}); geçmiş canlı ölçümlerle dolacak.", flush=True)
    return n


def ders_saati(t: float) -> bool:
    """Modellerin eğitildiği saatler: hafta içi 08.00-17.59."""
    z = datetime.fromtimestamp(t)
    return z.weekday() < 5 and 8 <= z.hour < 18


def mesaj(m: Modeller, takip: Takip, simdi: float) -> dict:
    """Uygulamaya giden özet. Yalnızca sınıfa ait sayılar ve etiketler içerir."""
    g, eksik, dolu = takip.girdi(simdi)
    r = {"v": 1, "ts": int(simdi), "ready": not eksik}
    if eksik:
        return r | {"missing": list(dict.fromkeys(EKSIK_ANAHTAR[e] for e in eksik)), "steps": {"have": dolu, "need": ADIM_SAYISI}}
    ders, z = ders_saati(g["bitis"]), datetime.fromtimestamp(g["bitis"])
    s = sinif_durumu(m, g["kisi"], g["sicaklik"], g["nem"], g["dis_sicaklik"], g["dis_nem"], z.hour + z.minute / 60, g["yedek"], ders, g["duzen"])
    r |= {"at": g["bitis"] + ADIM_SN, "inHours": ders, "people": int(g["kisi"]), "temp": round(float(g["sicaklik"][-1]), 1), "hum": round(float(g["nem"][-1])), "outTemp": round(g["dis_sicaklik"], 1)}
    r["sensor"] = {"ok": False, "fault": ARIZA_ANAHTAR[s["ariza"]]} if s["ariza"] else {"ok": True}
    if not s["ariza"]:
        r |= {"ac": {"state": KLIMA_ANAHTAR[s["klima"]], "p": round(s["klima_p"], 2)}, "room": GENEL_ANAHTAR[s["genel"]]}
    return r


def senaryo_mesaji(s: dict, an: dict, simdi: float) -> dict:
    """Paneldeki senaryo anının uygulamaya giden hâli (senaryo/yorumla.py sonucu). `scenario` alanı, uygulamada bunun ölçüm
    değil senaryo olduğunu yazdırır. Çalışmayan modelin alanı gönderilmez."""
    r = {"v": 1, "ts": int(simdi), "scenario": {"name": s["ad"][:60], "time": f"{an['dk'] // 60:02d}:{an['dk'] % 60:02d}", "live": bool(s.get("kamera"))}}
    for alan, ad, n in (("people", "kisi", 0), ("temp", "sicaklik", 1), ("hum", "nem", 0), ("outTemp", "dis_sicaklik", 1), ("co2", "co2", 0), ("sensorPeople", "kisi_tahmin", 0)):
        if an.get(ad) is not None:
            r[alan] = round(an[ad], n) if n else round(an[ad])
    if a := an.get("ariza"):
        r["sensor"] = {"ok": True} if a == "saglam" else {"ok": False, "fault": ARIZA_ANAHTAR[a]}
    if an.get("klima"):
        r |= {"ac": {"state": KLIMA_ANAHTAR[an["klima"]], "p": round(an["klima_p"], 2)}, "room": GENEL_ANAHTAR[an["genel"]]}
    ek = [[k.replace("_", " ")[:40], (f"{v:.4g}".replace(".", ",") if isinstance(v, float) else str(v))[:120]] for k, v in an.get("ek", {}).items() if v is not None]
    if ek:
        r["extra"] = ek[:6]
    return r | {"ready": any(k in r for k in ("sensor", "ac", "sensorPeople", "extra"))}


class SinifServisi:
    def __init__(self, ayar: Ayarlar, model_yolu: Path = MODEL_YOLU, kalibrasyon: Path = KALIBRASYON) -> None:
        import paho.mqtt.client as mqtt

        self.ayar, self.model = ayar, Modeller(model_yolu)
        self.kalibrasyon = kalibrasyon
        self.takip = Takip(json.loads(kalibrasyon.read_text(encoding="utf-8")) if kalibrasyon.is_file() else None)
        self.kalibresiz = [ad for ad in YEDEKLER if ad not in self.takip.farklar]
        self.konum = konum_oku(ayar.konum)
        self.kilit, self.dur = threading.Lock(), threading.Event()
        self.son: dict | None = None
        self.senaryo: tuple[float, dict, dict] | None = None  # (son haber, senaryo, an)
        self.son_giden: dict = {}
        self.konu, self.durum_konusu = f"{ayar.kok}/roomstate", f"{ayar.kok}/status/roomstate"
        n = gecmis_yukle(self.takip, ayar.kayit, time.time()) if ayar.kayit else 0
        print(f"Sınıf durumu: {n} geçmiş ölçüm okundu" if n else "Sınıf durumu: geçmiş ölçüm yok; ilk sonuç yaklaşık 70 dakikalık sensör verisinden sonra gelir", flush=True)
        if not self.konum:
            print("Sınıf durumu: dış hava için vision/.env dosyasına SINIF_KONUM=enlem,boylam yazın; yoksa klima ve genel durum söylenemez.", flush=True)
        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"aeroclass-sinif-{secrets.token_hex(4)}")
        if ayar.kullanici:
            c.username_pw_set(ayar.kullanici, ayar.sifre)
        if ayar.tls:
            c.tls_set(ca_certs=ayar.ca or None)
        c.will_set(self.durum_konusu, json.dumps({"online": False}), qos=1, retain=True)
        c.on_connect, c.on_message = self._baglandi, lambda _c, _u, m: self.al(m.topic, m.payload)
        c.reconnect_delay_set(1, 30)
        c.connect_async(ayar.host, ayar.port, keepalive=30)
        c.loop_start()
        self.c = c
        self.isler = [threading.Thread(target=f, daemon=True) for f in (self._yayin_dongusu, self._hava_dongusu)]
        for i in self.isler:
            i.start()

    def _baglandi(self, c, _u, _f, kod, _p) -> None:
        if kod.is_failure:
            print(f"Sınıf durumu: broker bağlantıyı reddetti ({kod})", flush=True)
            return
        konular = [(f"{self.ayar.kok}/occupancy", 0), (f"{self.ayar.kok}/analysis", 0)]
        if self.ayar.sensor_kok:
            konular.append((f"{self.ayar.sensor_kok}/+/telemetri", 0))
        c.subscribe(konular)
        c.publish(self.durum_konusu, json.dumps({"online": True, "fw": "aeroclass-ml-1"}), qos=1, retain=True)
        self.yayimla()

    def al(self, konu: str, ham: bytes, simdi: float | None = None) -> None:
        simdi = simdi or time.time()
        if konu.startswith(f"{self.ayar.kok}/"):
            try:
                d = json.loads(ham)
                k = d.get("count" if konu.endswith("/occupancy") else "people") if isinstance(d, dict) else None
            except (ValueError, UnicodeDecodeError):
                return
            with self.kilit:
                self.takip.ekle(simdi, "kisi", _sayi(k, 0, 500))
            return
        dg = dugum(konu.split("/")[-2]) if konu.count("/") else None
        if dg:
            with self.kilit:
                for ad, v in telemetri(ham).items():
                    self.takip.ekle(simdi, f"{dg}_{ad}", v)

    def _kendini_kalibre_et(self) -> None:
        """Kalibrasyonu olmayan yedek: 1 saatlik ortak ölçümle geçici, 6 saatte kalıcı fark ölçülür ve saklanır.

        Varsayım: kurulum gününde sensörler sağlamdır. Değilse düzeltildikten sonra `--kalibre` ile yenilenir."""
        if not self.kalibresiz:
            return
        self.takip.kalibre(self.kalibresiz)
        if yeni := self.takip.kalibre(self.kalibresiz, KALIBRE_KALICI):
            self.kalibresiz = [ad for ad in self.kalibresiz if ad not in yeni]
            sakla(self.kalibrasyon, {ad: f for ad, f in self.takip.farklar.items() if ad not in self.kalibresiz})
            print(f"Sınıf durumu: sensörler arası kalıcı fark ölçüldü {yeni}", flush=True)

    def hesapla(self, simdi: float | None = None) -> dict:
        with self.kilit:
            self._kendini_kalibre_et()
            self.son = mesaj(self.model, self.takip, simdi or time.time())
        return self.son

    def senaryo_goster(self, s: dict, an: dict) -> str:
        """Panelde açık olan senaryo anını uygulamaya gönderir. Gerçek sensörlerin sonucu varsa senaryo gönderilmez.

        Dönen: "gidiyor", "sensor" (telefonda gerçek ölçüm var) ya da "baglanti" (broker'a ulaşılamıyor)."""
        self.senaryo = (time.time(), s, an)
        if self.son and self.son["ready"]:
            return "sensor"
        if not self.c.is_connected():
            return "baglanti"
        if {k: v for k, v in senaryo_mesaji(s, an, 0).items() if k != "ts"} != self.son_giden:
            self.yayimla()
        return "gidiyor"

    def yayimla(self) -> None:
        simdi, m = time.time(), self.hesapla()
        if not m["ready"] and self.senaryo and simdi - self.senaryo[0] < SENARYO_SN:
            m = senaryo_mesaji(*self.senaryo[1:], simdi)
        self.son_giden = {k: v for k, v in m.items() if k != "ts"}
        self.c.publish(self.konu, json.dumps(m, ensure_ascii=False, separators=(",", ":")))

    def _yayin_dongusu(self) -> None:
        while not self.dur.wait(YAYIN_SN):
            if self.c.is_connected():
                self.yayimla()

    def _hava_dongusu(self) -> None:
        while self.konum:
            try:
                s, n = dis_hava(self.konum)
                with self.kilit:
                    self.takip.ekle(time.time(), "dis_sicaklik", s)
                    self.takip.ekle(time.time(), "dis_nem", n)
                bekle = HAVA_SN
            except (OSError, ValueError, KeyError) as e:  # hava servisi analizi durdurmasın; son değer 2 saat geçerli
                print(f"Sınıf durumu: dış hava alınamadı ({type(e).__name__}); bir dakika sonra yeniden denenecek", flush=True)
                bekle = 60
            if self.dur.wait(bekle):
                return

    def kapat(self) -> None:
        self.dur.set()
        if self.c.is_connected():
            self.c.publish(self.durum_konusu, json.dumps({"online": False}), qos=1, retain=True).wait_for_publish(2)
        self.c.disconnect()
        self.c.loop_stop()


def sakla(yol: Path, farklar: dict[str, float]) -> None:
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(json.dumps(farklar), encoding="utf-8")


def kalibre_et(ayar: Ayarlar, yol: Path = KALIBRASYON) -> dict[str, float]:
    if not ayar.kayit or not ayar.kayit.is_file():
        raise SystemExit("Kalibrasyon için AeroClass kayıt servisinin veritabanı gerekir (vision/data/aeroclass.db).")
    t = Takip()
    gecmis_yukle(t, ayar.kayit, time.time())
    f = t.kalibre()
    if not f:
        raise SystemExit("Kalibrasyon için Sol ile Orta ya da Sağ düğümden en az 1 saatlik ortak ölçüm gerekir.")
    sakla(yol, f)
    return f


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--aeroclass", type=Path, required=True, help="AeroClass kişi sayım servisinin .env dosyası")
    p.add_argument("--kalibre", action="store_true", help="sensörler sağlamken: son iki günün kaydından sensörler arası kalıcı farkı ölç ve sakla")
    p = p.parse_args()
    ayar = Ayarlar.oku(p.aeroclass)
    if p.kalibre:
        print("Sol düğümle fark (°C):", kalibre_et(ayar))
        raise SystemExit
    s = SinifServisi(ayar)
    try:
        while True:
            time.sleep(YAYIN_SN)
            print(json.dumps(s.son, ensure_ascii=False), flush=True)
    except KeyboardInterrupt:
        s.kapat()

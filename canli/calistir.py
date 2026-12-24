"""Canlı analiz: kişi sayısı (YOLO26), yüz ifadesi, yorgunluk ve dikkat durumu. Görüntü hiçbir yere kaydedilmez; dakikada bir satır sayı yazılır.

    python canli/calistir.py                  # TAPO_URL ortam değişkenindeki kamera
    python canli/calistir.py --kaynak 0       # bilgisayarın kamerası

Sonuçlar tarayıcıda açılan panelde görünür (http://127.0.0.1:8765, yalnızca bu bilgisayardan). Eski sade pencere: --goster

TAPO_URL örneği: rtsp://KULLANICI:SIFRE@KAMERA_IP:554/stream1  (Tapo uygulaması > Gelişmiş Ayarlar > Kamera Hesabı)
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import sys
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KOK / "yorgunluk"), str(KOK / "canli")]
from hizala import hizala  # noqa: E402

from duygu_modeli import SINIFLAR, Birlesik, varsayilan  # noqa: E402
from oznitelik import ADLAR, PENCERE_SN, SECILI, pencere_oznitelik  # noqa: E402
from panel import Panel  # noqa: E402
from yuz import AGIZ, SAG_GOZ, SOL_GOZ, SUTUNLAR, YuzOlcer, model_yolu  # noqa: E402


def _dikkat_modulu():
    """dikkat/oznitelik.py; yorgunluk/oznitelik.py ile aynı adı taşıdığı için ayrı adla yüklenir."""
    s = importlib.util.spec_from_file_location("dikkat_oznitelik", KOK / "dikkat" / "oznitelik.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


dikkat_oz = _dikkat_modulu()
UYKULU_ESIK = 0.7  # 0,5'te uyanık kişilere de sık sık "uykulu" deniyor (yorgunluk/esik.py)
DURUMLAR = ["odaklanmış", "dikkati dağınık", "uykulu"]
EN_KUCUK_YUZ = 48  # piksel; altında ifade ve göz ölçümü güvenilmez
YORGUN_EN_AZ_SN = 45  # bu kadar yüz verisi birikmeden yorgunluk söylenmez
YORGUN_EN_AZ_FPS = 8  # göz kırpma ~0,2 sn sürer; daha yavaş ölçümde kaçırılır
UNUT_SN = 10


class Kamera:
    """Yalnızca en yeni kareyi tutar; analiz yavaş kalırsa görüntü geriden gelmez."""

    def __init__(self, kaynak: str) -> None:
        self.dosya = Path(kaynak).is_file()
        self.kaynak = int(kaynak) if kaynak.isdigit() else kaynak
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
        self.c = cv2.VideoCapture(self.kaynak)
        if not self.c.isOpened():
            raise SystemExit("Kamera açılamadı. Adresi, kullanıcı adını ve aynı ağda olduğunuzu kontrol edin.")
        self.kare, self.no, self.acik, self.kilit = None, 0, True, threading.Lock()
        if not self.dosya:
            threading.Thread(target=self._oku, daemon=True).start()

    def _oku(self) -> None:
        while self.acik:
            tamam, k = self.c.read()
            if tamam:
                with self.kilit:
                    self.kare, self.no = k, self.no + 1
            else:  # bağlantı koptu: yeniden bağlan
                self.c.release()
                time.sleep(2)
                self.c = cv2.VideoCapture(self.kaynak)

    def al(self, son_no: int) -> tuple[np.ndarray | None, int, float]:
        """(kare, numara, zaman). Dosyada zaman videodan, kamerada saatten gelir."""
        if self.dosya:
            tamam, k = self.c.read()
            t = self.c.get(cv2.CAP_PROP_POS_MSEC) / 1000
            self.acik = tamam
            return (k if tamam else None), son_no + 1, t
        with self.kilit:
            yeni = self.no != son_no
            return (self.kare if yeni else None), self.no, time.monotonic()


@dataclass
class Kisi:
    olcer: YuzOlcer
    kutu: np.ndarray
    son: float
    olcum: deque = field(default_factory=deque)
    duygu: deque = field(default_factory=lambda: deque(maxlen=8))
    son_duygu: float = -9.0
    duygu_isi: Future | None = None
    son_yorgun: float = -9.0
    yorgun: float | None = None  # son 1 dakikada hesaplananların ortalaması: karar 2 dakikalık görüntüye dayanır
    yorgunlar: deque = field(default_factory=lambda: deque(maxlen=13))  # 5 sn arayla
    yuz_son: float = -9.0
    yuz_kutu: tuple[float, float, float, float] | None = None  # panelde yüzü bulanıklaştırmak için
    ham: deque = field(default_factory=deque)  # (t, dikkat ölçümü)
    dikkat: deque = field(default_factory=lambda: deque(maxlen=6))  # son 6 pencere (2 sn arayla) skoru
    son_dikkat: float = -9.0

    def durum(self, esik: float) -> str | None:
        """Uykulu > dağınık > odaklanmış. Yeterli ölçüm yoksa None."""
        if self.yorgun is not None and self.yorgun >= UYKULU_ESIK:
            return DURUMLAR[2]
        if len(self.dikkat) < 3:
            return None
        return DURUMLAR[int(np.mean(self.dikkat) > esik)]


def bas_bolgesi(kare: np.ndarray, kutu: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Kişi kutusunun üst bölümü. Oturan ve ayakta duran kişide başı içerecek kadar geniş alınır."""
    x1, y1, x2, y2 = kutu
    g, b = x2 - x1, y2 - y1
    boy = min(b, max(g * 1.1, b * 0.45))
    Y, X = kare.shape[:2]
    a, c = int(max(0, x1 - 0.1 * g)), int(max(0, y1 - 0.08 * b))
    return kare[c : int(min(Y, y1 + boy)), a : int(min(X, x2 + 0.1 * g))], a, c


class Analiz:
    def __init__(self, yolo: str, duygu: list[Path], en_cok_yuz: int, yolo_aralik: float = 0.5, bekle: bool = False) -> None:
        from ultralytics import YOLO

        self.yolo, self.duygu, self.en_cok = YOLO(yolo), Birlesik(duygu), en_cok_yuz
        y = joblib.load(KOK / "modeller" / "yorgunluk.joblib")
        assert y["oznitelikler"] == SECILI, "yorgunluk modeli eski özniteliklerle eğitilmiş"
        self.yorgun = y["model"]
        dk = joblib.load(KOK / "modeller" / "dikkat.joblib")
        assert dk["oznitelikler"] == dikkat_oz.ADLAR, "dikkat modeli eski özniteliklerle eğitilmiş"
        self.dikkat, self.esik = dk["model"], dk["esik"]
        self.model = model_yolu(KOK / "modeller")
        self.kisiler: dict[int, Kisi] = {}
        self.sayi, self.son_yolo = 0, -99.0
        self.aralik, self.bekle, self.taze = yolo_aralik, bekle, max(1.5, 2.5 * yolo_aralik)
        self.havuz = ThreadPoolExecutor(1)
        self.duygu_havuzu = ThreadPoolExecutor(1)  # ağır model, göz ölçümünü yavaşlatmasın
        self.yuz_havuzu = ThreadPoolExecutor(min(4, os.cpu_count() or 1))  # kişiler aynı anda ölçülür
        self.is_: Future | None = None
        self.ms: dict[str, float] = {}

    def olc_sure(self, ad: str, basla: float) -> None:
        """Panelde gösterilen süreler; ani sıçramalar yumuşatılır."""
        s = 1000 * (time.perf_counter() - basla)
        self.ms[ad] = 0.9 * self.ms.get(ad, s) + 0.1 * s

    def _yolo(self, kare: np.ndarray):
        b = time.perf_counter()
        s = self.yolo.track(kare, classes=[0], conf=0.35, persist=True, verbose=False)[0].boxes.cpu()
        self.olc_sure("kişi bulma", b)
        return s

    def _duygu(self, yuz: np.ndarray) -> np.ndarray:
        b = time.perf_counter()
        s = self.duygu.olasilik(yuz)
        self.olc_sure("ifade", b)
        return s

    def kisi_bul(self, kare: np.ndarray, t: float) -> None:
        """YOLO ayrı iş parçacığında çalışır; yoksa her çalıştığında göz ölçümü kesilir ve kırpmalar kaçar."""
        if self.is_ is None and t - self.son_yolo >= self.aralik:
            self.son_yolo = t
            self.is_ = self.havuz.submit(self._yolo, kare)
        if self.is_ is None or not (self.bekle or self.is_.done()):
            return
        s, self.is_ = self.is_.result(), None
        self.sayi = len(s)
        kutular = [] if s.id is None else zip(s.id.int().tolist(), s.xyxy.numpy(), strict=True)
        for no, kutu in kutular:
            if no in self.kisiler:
                self.kisiler[no].kutu, self.kisiler[no].son = kutu, t
            elif len(self.kisiler) < self.en_cok:
                self.kisiler[no] = Kisi(YuzOlcer(self.model), kutu, t)
        for no in [n for n, k in self.kisiler.items() if t - k.son > UNUT_SN]:
            self.kisiler.pop(no).olcer.kapat()

    def yuz_isle(self, kare: np.ndarray, k: Kisi, t: float) -> None:
        bolge, sol, ust = bas_bolgesi(kare, k.kutu)
        if min(bolge.shape[:2]) < 20:
            return
        o = 640 / max(bolge.shape[:2])  # eğitim videoları da 640 piksele getirilmişti
        m, n = k.olcer.olc(cv2.resize(bolge, None, fx=o, fy=o), t)
        ham = k.olcer.ham
        if n is not None and m[9] / o < EN_KUCUK_YUZ:
            m, n, ham = [t, 0] + [np.nan] * 8, None, None
        self.dikkat_isle(k, ham, t)
        k.olcum.append(m)
        while k.olcum and t - k.olcum[0][0] > PENCERE_SN:
            k.olcum.popleft()
        if n is None:
            return
        k.yuz_son = t
        (x1, y1), (x2, y2) = n.min(0) / o, n.max(0) / o
        k.yuz_kutu = (sol + x1, ust + y1, sol + x2, ust + y2)
        if k.duygu_isi and (self.bekle or k.duygu_isi.done()):
            k.duygu.append(k.duygu_isi.result())
            k.duygu_isi = None
        if k.duygu_isi is None and t - k.son_duygu >= 0.25:
            n = n / o
            yuz = hizala(bolge, n[list(SAG_GOZ)].mean(0), n[list(SOL_GOZ)].mean(0), n[list(AGIZ)].mean(0))
            k.duygu_isi = self.duygu_havuzu.submit(self._duygu, yuz)
            k.son_duygu = t
        if t - k.son_yorgun >= 5:
            k.son_yorgun, y = t, self.yorgunluk(k)
            k.yorgunlar.append(y) if y is not None else k.yorgunlar.clear()
            k.yorgun = float(np.mean(k.yorgunlar)) if k.yorgunlar else None

    def dikkat_isle(self, k: Kisi, ham: list[float] | None, t: float) -> None:
        if k.ham and t - k.ham[-1][0] < 0.9 / dikkat_oz.HIZ:  # eğitimdeki ölçüm hızı
            return
        k.ham.append((t, ham or [np.nan] * dikkat_oz.HAM))
        while t - k.ham[0][0] > dikkat_oz.PENCERE_SN:
            k.ham.popleft()
        if t - k.son_dikkat < 2 or t - k.ham[0][0] < 0.9 * dikkat_oz.PENCERE_SN:
            return
        k.son_dikkat = t
        o = dikkat_oz.pencere_oznitelik(np.array([h for _, h in k.ham]))
        if o is None:
            k.dikkat.clear()
            return
        x = pd.DataFrame([o], columns=dikkat_oz.ADLAR)
        m = self.dikkat
        k.dikkat.append(float(m.decision_function(x)[0] if hasattr(m, "decision_function") else m.predict_proba(x)[0, 1]))

    def yorgunluk(self, k: Kisi) -> float | None:
        d = pd.DataFrame(k.olcum, columns=SUTUNLAR)
        sure = d.t.iloc[-1] - d.t.iloc[0]
        if sure < YORGUN_EN_AZ_SN or len(d) / sure < YORGUN_EN_AZ_FPS:
            return None
        o = pencere_oznitelik(d)
        return None if o is None else float(self.yorgun.predict_proba(pd.DataFrame([o], columns=ADLAR)[SECILI])[0, 1])

    def adim(self, kare: np.ndarray, t: float) -> None:
        self.kisi_bul(kare, t)
        b = time.perf_counter()
        list(self.yuz_havuzu.map(lambda k: self.yuz_isle(kare, k, t), [k for k in self.kisiler.values() if t - k.son <= self.taze]))
        self.olc_sure("yüz ölçümü", b)

    def kapat(self) -> None:
        self.havuz.shutdown()
        self.duygu_havuzu.shutdown()
        self.yuz_havuzu.shutdown()
        for k in self.kisiler.values():
            k.olcer.kapat()

    def durum(self, t: float) -> list[Kisi]:
        """Son 2 saniyede yüzü okunan kişiler."""
        return [k for k in self.kisiler.values() if t - k.yuz_son <= 2 and k.duygu]


def panel_bilgisi(a: Analiz, boyut: tuple[int, int], t: float, fps: float) -> dict:
    """Panelin bir karede gösterdiği her şey. Kutular 0-1 arasıdır; kişi numarası yalnızca ekrandaki izdir, kimlik değildir."""
    Y, X = boyut
    kisiler = []
    for no, k in a.kisiler.items():
        if t - k.son > a.taze:
            continue
        yuz = t - k.yuz_son <= 2 and bool(k.duygu)
        o = np.mean(k.duygu, axis=0) if yuz else None
        durum = k.durum(a.esik) if yuz else None
        kisiler.append({
            "no": no,
            "kutu": [round(float(v), 4) for v in k.kutu / [X, Y, X, Y]],
            "yuz_kutu": [round(float(v), 4) for v in np.array(k.yuz_kutu) / [X, Y, X, Y]] if t - k.yuz_son <= 2 else None,
            "yuz": yuz,
            "ifade": o.round(3).tolist() if yuz else None,
            "yorgun": round(k.yorgun, 3) if yuz and k.yorgun is not None else None,
            "durum": DURUMLAR.index(durum) if durum else None,
        })
    return {"sayi": a.sayi, "kisiler": kisiler, "fps": round(fps, 1), "ms": {k: round(v, 1) for k, v in a.ms.items()}}


class Dakika:
    """Saniyelik örnekleri toplayıp dakikada bir satır yazar."""

    BASLIK = ["t", "kisi_kamera", "kisi_sensor", "yuz_sayisi", "kapsama", *[f"ifade_{s}" for s in SINIFLAR], "yorgunluk", "enerji", "odaklanmis", "dikkati_daginik", "uykulu"]

    def __init__(self, yol: Path) -> None:
        yol.parent.mkdir(parents=True, exist_ok=True)
        if yol.exists() and yol.open(encoding="utf-8").readline().strip().split(",") != self.BASLIK:
            yol.rename(yol.with_name(f"{yol.stem}_eski_{datetime.now():%Y%m%d_%H%M%S}.csv"))  # sütunlar değişti: eski kayıt korunur
        yeni = not yol.exists()
        self.f = yol.open("a", newline="", encoding="utf-8")
        self.w = csv.writer(self.f)
        if yeni:
            self.w.writerow(self.BASLIK)
        self.ornek: list[tuple] = []
        self.basla = self.son = None

    def ekle(self, t: float, a: Analiz) -> None:
        if self.basla is None:
            self.basla = self.son = t
        if t - self.son >= 1:
            self.son = t
            y = a.durum(t)
            ifade = np.mean([np.mean(k.duygu, axis=0) for k in y], axis=0) if y else None
            yorgun = [k.yorgun for k in y if k.yorgun is not None]
            durum = [s for k in y if (s := k.durum(a.esik))]
            self.ornek.append((a.sayi, len(y), ifade, np.mean(yorgun) if yorgun else None, [durum.count(s) / len(durum) for s in DURUMLAR] if durum else None))
        if t - self.basla >= 60:
            self.yaz()
            self.basla = t

    def yaz(self) -> None:
        if not self.ornek:
            return
        kisi, yuz = (float(np.mean([o[i] for o in self.ornek])) for i in (0, 1))
        ifade = [o[2] for o in self.ornek if o[2] is not None]
        yorgun = [o[3] for o in self.ornek if o[3] is not None]
        y = float(np.mean(yorgun)) if yorgun else None
        durum = [o[4] for o in self.ornek if o[4] is not None]
        self.w.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M"), int(np.median([o[0] for o in self.ornek])), "", round(yuz, 1), round(min(1, yuz / kisi), 2) if kisi else "",
            *(np.mean(ifade, axis=0).round(3) if ifade else [""] * 7), "" if y is None else round(y, 3), "" if y is None else round(1 - y, 3),
            *(np.mean(durum, axis=0).round(3) if durum else [""] * 3),
        ])  # fmt: skip
        self.f.flush()
        self.ornek = []


def yazi(kare: np.ndarray, satirlar: list[tuple[int, int, str]], font) -> np.ndarray:
    """OpenCV Türkçe harf çizemez; yazılar Pillow ile konur."""
    from PIL import Image, ImageDraw

    g = Image.fromarray(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))
    c = ImageDraw.Draw(g)
    for x, y, s in satirlar:
        c.rectangle(c.textbbox((x, y), s, font=font), fill=(20, 20, 20))
        c.text((x, y), s, font=font, fill=(255, 255, 255))
    return cv2.cvtColor(np.asarray(g), cv2.COLOR_RGB2BGR)


def ciz(kare: np.ndarray, a: Analiz, t: float, fps: float, font) -> np.ndarray:
    kare, s = kare.copy(), [(12, 10, f"Kişi: {a.sayi}   Yüzü okunan: {len(a.durum(t))}   {fps:.0f} kare/sn")]
    for k in a.kisiler.values():
        if t - k.son > a.taze:
            continue
        x1, y1, x2, y2 = k.kutu.astype(int)
        cv2.rectangle(kare, (x1, y1), (x2, y2), (200, 160, 60), 2)
        if t - k.yuz_son <= 2 and k.duygu:
            o = np.mean(k.duygu, axis=0)
            yorgun = "ölçülüyor" if k.yorgun is None else f"%{100 * k.yorgun:.0f}"
            s += [(x1 + 4, y1 + 4, f"{SINIFLAR[int(o.argmax())]} %{100 * o.max():.0f}"), (x1 + 4, y1 + 32, f"yorgunluk: {yorgun}"), (x1 + 4, y1 + 60, f"durum: {k.durum(a.esik) or 'ölçülüyor'}")]
        else:
            s.append((x1 + 4, y1 + 4, "yüz okunamıyor"))
    return yazi(kare, s, font)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--kaynak", default=os.environ.get("TAPO_URL"))
    p.add_argument("--yolo", default="yolo26m.pt")
    p.add_argument("--yolo-aralik", type=float, default=0.5, help="kişi bulma aralığı (sn)")
    p.add_argument("--duygu", type=Path, nargs="+", default=varsayilan(), help="birden çok model verilirse olasılıkları ortalanır")
    p.add_argument("--en-cok-yuz", type=int, default=8)
    p.add_argument("--cikti", type=Path, default=KOK / "veri" / "canli" / "dakika.csv")
    p.add_argument("--goster", action="store_true", help="panel yerine sade OpenCV penceresi")
    p.add_argument("--port", type=int, default=8765)
    p = p.parse_args()
    if not p.kaynak:
        raise SystemExit("Kamera adresi yok: TAPO_URL ortam değişkenini ayarlayın ya da --kaynak 0 yazın.")
    from matplotlib import font_manager
    from PIL import ImageFont

    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 22)
    kamera, dk = Kamera(p.kaynak), Dakika(p.cikti)
    a = Analiz(p.yolo, p.duygu, p.en_cok_yuz, p.yolo_aralik, bekle=kamera.dosya)
    print("Duygu modeli:", a.duygu.ad, "| çıkış:", "q" if p.goster else "Ctrl+C", flush=True)
    panel = None
    if not p.goster:
        import webbrowser

        panel = Panel(DURUMLAR, SINIFLAR, {"kisi": Path(p.yolo).stem, "duygu": a.duygu.ad}, p.port)
        print("Panel:", panel.adres, flush=True)
        webbrowser.open(panel.adres)
    no, t, zaman = 0, 0.0, deque(maxlen=30)
    try:
        while kamera.acik:
            kare, no, yeni_t = kamera.al(no)
            if kare is None:
                time.sleep(0.003)
                continue
            t = yeni_t
            a.adim(kare, t)
            dk.ekle(t, a)
            zaman.append(time.monotonic())
            fps = (len(zaman) - 1) / max(zaman[-1] - zaman[0], 1e-6) if len(zaman) > 1 else 0
            if panel:
                panel.guncelle(kare, panel_bilgisi(a, kare.shape[:2], t, fps))
            else:
                cv2.imshow("AeroClass ML", ciz(kare, a, t, fps, font))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        dk.yaz()
        kamera.acik = False
        if panel:
            panel.kapat()
        a.kapat()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

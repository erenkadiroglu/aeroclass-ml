"""Canlı analiz: kişi sayısı (YOLO26), yüz ifadesi, yorgunluk ve dikkat durumu. Görüntü hiçbir yere kaydedilmez; dakikada bir satır sayı yazılır.

    python canli/calistir.py                  # TAPO_URL ortam değişkenindeki kamera
    python canli/calistir.py --kaynak 0       # bilgisayarın kamerası

Sonuçlar tarayıcıda açılan panelde görünür (http://127.0.0.1:8765, yalnızca bu bilgisayardan). Eski sade pencere: --goster
AeroClass mobil uygulamasına da göndermek için: --aeroclass D:\\AeroClass-main\\vision\\.env (canli/aeroclass.py).
Bu verilince ve --kaynak yazılmazsa kamera o dosyadaki RTSP_URL'dir (Tapo, 1080p ana akış).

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
sys.path[:0] = [str(KOK / "yorgunluk"), str(KOK / "canli"), str(KOK / "sinif_durumu")]
from hizala import hizala  # noqa: E402

from duygu_modeli import GRUP_ADLARI, SINIFLAR, Birlesik, grupla, varsayilan  # noqa: E402
from oznitelik import ADLAR, KAYMA_SN, KOLONLAR, NORMAL_SN, PENCERE_SN, kalibre, pencere_oznitelik  # noqa: E402
from panel import Panel  # noqa: E402
from yuz import AGIZ, SAG_GOZ, SOL_GOZ, SUTUNLAR, YuzOlcer, model_yolu  # noqa: E402


def _dikkat_modulu():
    """dikkat/oznitelik.py; yorgunluk/oznitelik.py ile aynı adı taşıdığı için ayrı adla yüklenir."""
    s = importlib.util.spec_from_file_location("dikkat_oznitelik", KOK / "dikkat" / "oznitelik.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


dikkat_oz = _dikkat_modulu()
UYKULU_ESIK = 0.65  # 0,5'te uyanık kişilere de sık sık "uykulu" deniyor (yorgunluk/esik.py)
DURUMLAR = ["odaklanmış", "dikkati dağınık", "uykulu"]
EN_KUCUK_YUZ = 48  # piksel; altında ifade ve göz ölçümü güvenilmez
OLCUM_HIZI = 15  # saniyede yüz ölçümü; eğitim videoları da bu hızda ölçüldü, kamera daha hızlıysa kareler atlanır
NORMAL_EN_AZ = 3  # kişinin normali için en az bu kadar pencere (yaklaşık 1 dakika) gerekir
BAS_ACISI = 25  # derece; ilgiyle izleyenler (DAiSEE) kendi normalinden bu kadar uzağa neredeyse hiç dönmüyor (dikkat/bas_acisi.py)
# Telefon (canli/telefon_sec.py): ekran kartında ikinci bir YOLO geçişi 1280 pikselde yalnız telefon arar, güven 0,20; COCO'nun
# ayrı yarısında yakalama %73 -> %85, yanlış alarm değişmedi. Kişiler 640 pikselde kalır: 1280'de yakındaki kişiler bölünüp
# kaçıyor (kişi AP 0,645 -> 0,565, sayım hatası 0,28 -> 0,45; sonuclar/canli/yolo_1280.csv). Ekran kartı yoksa tek geçiş, 0,35.
TELEFON_GPU, TELEFON_CPU = (1280, 0.20), (640, 0.35)  # (girdi boyutu, güven)
KISI_GUVEN = 0.35  # kişi sayımı bu eşikle ölçüldü (canli/yolo_karsilastir.py)
KISI, TELEFON = 0, 67  # COCO sınıfları
EN_AZ_PARLAKLIK, EN_AZ_NETLIK = 18, 5  # yüzün ortalama grisi; kontrast / kumlanma. Altında göz kırpmalar seçilemiyor (canli/isik_testi.py)
YORGUN_EN_AZ_FPS = 8  # göz kırpma ~0,2 sn sürer; daha yavaş ölçümde kaçırılır
UNUT_SN = 45  # kısa süre kaybolan kişinin normali silinmesin


class Kamera:
    """Yalnızca en yeni kareyi tutar; analiz yavaş kalırsa görüntü geriden gelmez."""

    def __init__(self, kaynak: str) -> None:
        self.dosya = Path(kaynak).is_file()
        self.kaynak = int(kaynak) if kaynak.isdigit() else kaynak
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
        self.c = cv2.VideoCapture(self.kaynak)
        if not self.c.isOpened():
            raise SystemExit("Kamera açılamadı. Tapo için: kamera ve bilgisayar aynı ağda mı, Kamera Hesabı adı/şifresi doğru mu, Tapo uygulamasında canlı izleme kapalı mı?")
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
    duygu: deque = field(default_factory=lambda: deque(maxlen=6))  # son 6 okuma, 0,25 sn arayla: 1,5 saniyelik ortalama
    son_duygu: float = -9.0
    duygu_isi: Future | None = None
    son_yorgun: float = -9.0
    yorgun: float | None = None  # son 30 saniyede hesaplananların ortalaması: karar 1 dakikalık görüntüye dayanır
    yorgunlar: deque = field(default_factory=lambda: deque(maxlen=7))  # 5 sn arayla
    normal_pencere: list = field(default_factory=list)  # ilk 2 dakikanın pencereleri: kişinin normali
    son_normal: float = -99.0
    ilk: float | None = None  # yüzün ilk okunduğu an
    yonler: list = field(default_factory=list)  # ilk 2 dakikanın baş yönleri
    son_olcum: float = -9.0
    bolge: np.ndarray | None = None  # yüzün arandığı kadraj
    telefon: deque = field(default_factory=lambda: deque(maxlen=8))  # son 8 YOLO taramasında (4 sn) telefon var mı
    isik: deque = field(default_factory=lambda: deque(maxlen=10))  # son 10 saniyede ışık yetti mi
    son_isik: float = -9.0
    yuz_son: float = -9.0
    yuz_kutu: tuple[float, float, float, float] | None = None  # panelde yüzü bulanıklaştırmak için
    ham: deque = field(default_factory=deque)  # (t, dikkat ölçümü)
    dikkat: deque = field(default_factory=lambda: deque(maxlen=6))  # son 6 pencere (2 sn arayla) skoru
    son_dikkat: float = -9.0

    def los(self) -> bool:
        return len(self.isik) >= 3 and float(np.mean(self.isik)) < 0.5

    def bas_cevrik(self) -> bool:
        """Son 5 saniyenin çoğunda başı, kendi alışılmış yönünden BAS_ACISI kadar uzakta mı?"""
        if len(self.yonler) < 20 or not self.ham:
            return False
        yon = np.array([h[0] for t, h in self.ham if self.ham[-1][0] - t <= 5])
        return len(yon) >= 15 and np.mean(np.abs(yon - np.median(self.yonler)) > BAS_ACISI) > 0.6  # NaN (yüz yok) sayılmaz

    def durum(self, esik: float) -> tuple[str, str] | None:
        """(durum, neden). Önce doğrudan görülen nedenler, sonra modeller. Yeterli ölçüm yoksa None."""
        if len(self.telefon) >= 6 and np.mean(self.telefon) > 0.6:
            return DURUMLAR[1], "telefon"
        if self.bas_cevrik():
            return DURUMLAR[1], "başka yöne bakıyor"
        if self.yorgun is not None and self.yorgun >= UYKULU_ESIK:
            return DURUMLAR[2], "göz ve yüz ölçümleri"
        if len(self.dikkat) < 3:
            return None
        dagilmis = np.mean(self.dikkat) > esik
        return DURUMLAR[int(dagilmis)], "hareket örüntüsü" if dagilmis else ""

    def bekleme(self, t: float) -> str:
        """Uykululuk kararı verilemiyorsa nedeni."""
        if self.los():
            return "ışık yetersiz"
        return "" if self.yorgun is not None or self.ilk is None else f"normali öğreniliyor, {max(0, 60 - int(t - self.ilk))} sn"


def bas_bolgesi(kare: np.ndarray, kutu: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Kişi kutusunun üst bölümü. Oturan ve ayakta duran kişide başı içerecek kadar geniş alınır."""
    x1, y1, x2, y2 = kutu
    g, b = x2 - x1, y2 - y1
    boy = min(b, max(g * 1.1, b * 0.45))
    Y, X = kare.shape[:2]
    a, c = int(max(0, x1 - 0.1 * g)), int(max(0, y1 - 0.08 * b))
    return kare[c : int(min(Y, y1 + boy)), a : int(min(X, x2 + 0.1 * g))], a, c


def ortusme(a: np.ndarray, b: np.ndarray) -> float:
    """İki kutunun kesişimi / birleşimi."""
    k = np.clip(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0, None).prod()
    return float(k / ((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - k + 1e-6))


def tekille(kutular: list[tuple[int, np.ndarray]]) -> list[tuple[int, np.ndarray]]:
    """Aynı kişiye çizilen ikinci kutuyu atar."""
    sonuc: list[tuple[int, np.ndarray]] = []
    for no, k in sorted(kutular, key=lambda x: (x[0] < 0, x[0])):  # eski iz kalır
        if all(ortusme(k, b) < 0.7 for _, b in sonuc):
            sonuc.append((no, k))
    return sonuc


def elinde(telefon: np.ndarray, kisi: np.ndarray) -> bool:
    """Telefonun ortası, yanlara %10 genişletilmiş kişi kutusunun içinde mi?"""
    x, y, g = (telefon[0] + telefon[2]) / 2, (telefon[1] + telefon[3]) / 2, 0.1 * (kisi[2] - kisi[0])
    return bool(kisi[0] - g < x < kisi[2] + g and kisi[1] < y < kisi[3])


def oynadi(eski: np.ndarray, yeni: np.ndarray) -> bool:
    """Kişi gerçekten yer değiştirdi mi, yoksa kutu mu titriyor?"""
    return bool(np.abs(yeni - eski).max() > 0.15 * (eski[2] - eski[0]))


def yuz_isigi(yuz: np.ndarray) -> tuple[float, float]:
    """(parlaklık, netlik): ortalama gri ve kontrastın kumlanmaya oranı. Kum tahmini: Immerkær, 1996."""
    g = cv2.cvtColor(yuz, cv2.COLOR_BGR2GRAY).astype(np.float32)
    kum = np.sqrt(np.pi / 2) / 6 * np.abs(cv2.filter2D(g, -1, np.float32([[1, -2, 1], [-2, 4, -2], [1, -2, 1]]))[1:-1, 1:-1]).mean()
    return float(g.mean()), float(g.std() / (kum + 1e-6))


class Analiz:
    def __init__(self, yolo: str, duygu: list[Path], en_cok_yuz: int, yolo_aralik: float = 0.5, bekle: bool = False) -> None:
        from ultralytics import YOLO

        self.yolo, self.duygu, self.en_cok = YOLO(yolo), Birlesik(duygu), en_cok_yuz
        import torch

        self.telefon_ayari = TELEFON_GPU if torch.cuda.is_available() else TELEFON_CPU
        self.telefon_yolo = YOLO(yolo) if self.telefon_ayari[0] != 640 else None  # ayrı nesne: takipçinin durumu karışmasın
        y = joblib.load(KOK / "modeller" / "yorgunluk.joblib")
        assert y["oznitelikler"] == KOLONLAR, "yorgunluk modeli eski özniteliklerle eğitilmiş"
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

    def _yolo(self, kare: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(kişi kutuları, takip numaraları, telefon kutuları)"""
        b = time.perf_counter()
        boyut, guven = self.telefon_ayari
        ayri = boyut != 640  # telefon ikinci geçişte aranır
        s = self.yolo.track(kare, classes=[KISI] if ayri else [KISI, TELEFON], conf=KISI_GUVEN if ayri else min(KISI_GUVEN, guven), persist=True, verbose=False)[0].boxes.cpu()
        sinif, xy, g = s.cls.int().numpy(), s.xyxy.numpy(), s.conf.numpy()
        izler = np.full(len(xy), -1) if s.id is None else s.id.int().numpy()
        kisi = (sinif == KISI) & (g >= KISI_GUVEN)
        if not ayri:
            telefon = xy[(sinif == TELEFON) & (g >= guven)]
        else:
            telefon = self.telefon_yolo.predict(kare, classes=[TELEFON], conf=guven, imgsz=boyut, verbose=False)[0].boxes.cpu().xyxy.numpy()
        self.olc_sure("kişi bulma", b)
        return xy[kisi], izler[kisi], telefon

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
        (xy, izler, telefonlar), self.is_ = self.is_.result(), None
        kisiler = tekille([(int(no), k) for no, k in zip(izler, xy, strict=True)])
        self.sayi = len(kisiler)
        for no, kutu in kisiler:
            if no < 0:
                continue
            if no not in self.kisiler:
                self._yeni_kisi(no, kutu, t, {n for n, _ in kisiler})
            if (k := self.kisiler.get(no)) is not None:
                k.kutu, k.son = kutu, t
                k.telefon.append(any(elinde(tel, kutu) for tel in telefonlar))
        for no in [n for n, k in self.kisiler.items() if t - k.son > UNUT_SN]:
            self.kisiler.pop(no).olcer.kapat()

    def _yeni_kisi(self, no: int, kutu: np.ndarray, t: float, gorunen: set[int]) -> None:
        """Takip numarası değişen kişi yeni sayılmaz: az önce aynı yerde kaybolanın ölçümleri devralınır."""
        eski = [(ortusme(k.kutu, kutu), n) for n, k in self.kisiler.items() if n not in gorunen]
        if eski and max(eski)[0] > 0.3:
            self.kisiler[no] = self.kisiler.pop(max(eski)[1])
        elif sum(t - k.son <= self.taze for k in self.kisiler.values()) < self.en_cok:
            self.kisiler[no] = Kisi(YuzOlcer(self.model), kutu, t)

    def yuz_isle(self, kare: np.ndarray, k: Kisi, t: float) -> None:
        if t - k.son_olcum < 0.9 / OLCUM_HIZI:
            return
        k.son_olcum = t
        # Kadraj, kişi kutusu titredikçe oynamaz; oynarsa başı kıpırdamış gibi ölçülür.
        if k.bolge is None or oynadi(k.bolge, k.kutu):
            k.bolge = k.kutu.copy()
        bolge, sol, ust = bas_bolgesi(kare, k.bolge)
        if min(bolge.shape[:2]) < 20:
            return
        o = 640 / max(bolge.shape[:2])  # eğitim videoları da 640 piksele getirilmişti
        kucuk = cv2.resize(bolge, None, fx=o, fy=o)
        m, n = k.olcer.olc(kucuk, t)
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
        k.ilk = t if k.ilk is None else k.ilk
        (x1, y1), (x2, y2) = n.min(0) / o, n.max(0) / o
        k.yuz_kutu = (sol + x1, ust + y1, sol + x2, ust + y2)
        if t - k.son_isik >= 1:
            k.son_isik = t
            (a, c), (b, d) = n.min(0).clip(0).astype(int), n.max(0).astype(int)
            g, q = (kucuk, 1.0) if o < 1 else (bolge, o)  # büyütme kumu gizler; ölçüm modelin gördüğü en küçük hâlde yapılır
            if min((yuz := g[int(c / q) : int(d / q), int(a / q) : int(b / q)]).shape[:2]) > 8:
                parlak, net = yuz_isigi(yuz)
                k.isik.append(parlak >= EN_AZ_PARLAKLIK and net >= EN_AZ_NETLIK)
        if k.duygu_isi and (self.bekle or k.duygu_isi.done()):
            k.duygu.append(k.duygu_isi.result())
            k.duygu_isi = None
        if k.duygu_isi is None and t - k.son_duygu >= 0.25:  # kısa ifadeler (şaşırma) 4 sn ortalamada kayboluyordu
            n = n / o
            yuz = hizala(bolge, n[list(SAG_GOZ)].mean(0), n[list(SOL_GOZ)].mean(0), n[list(AGIZ)].mean(0))
            k.duygu_isi = self.duygu_havuzu.submit(self._duygu, yuz)
            k.son_duygu = t
        if t - k.son_yorgun >= 5:
            k.son_yorgun = t
            self.yorgunluk(k, t)

    def dikkat_isle(self, k: Kisi, ham: list[float] | None, t: float) -> None:
        if k.ham and t - k.ham[-1][0] < 0.9 / dikkat_oz.HIZ:  # eğitimdeki ölçüm hızı
            return
        k.ham.append((t, ham or [np.nan] * dikkat_oz.HAM))
        if ham and len(k.yonler) < NORMAL_SN * dikkat_oz.HIZ:
            k.yonler.append(ham[0])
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

    def yorgunluk(self, k: Kisi, t: float) -> None:
        d = pd.DataFrame(k.olcum, columns=SUTUNLAR)
        sure = d.t.iloc[-1] - d.t.iloc[0]
        if sure < 0.9 * PENCERE_SN or len(d) / sure < YORGUN_EN_AZ_FPS or k.los() or (o := pencere_oznitelik(d)) is None:
            k.yorgunlar.clear()
            k.yorgun = None
            return
        p = pd.DataFrame([o], columns=ADLAR)
        if len(k.normal_pencere) < NORMAL_SN // KAYMA_SN - 1 and t - k.son_normal >= KAYMA_SN:  # eğitimdeki gibi 15 sn arayla 7 pencere
            k.normal_pencere.append(p.iloc[0])
            k.son_normal = t
        if len(k.normal_pencere) < NORMAL_EN_AZ:
            return
        normal = pd.DataFrame(k.normal_pencere).mean()
        k.yorgunlar.append(float(self.yorgun.predict_proba(kalibre(p, normal))[0, 1]))
        k.yorgun = float(np.mean(k.yorgunlar))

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

    def durumu(self, k: Kisi, t: float) -> tuple[str, str] | None:
        """Kişinin şu anki durumu. Yüz okunamıyorsa yalnızca telefon söylenir: telefona bakanın başı eğiktir, yüzü çoğu zaman görünmez."""
        d = k.durum(self.esik) if t - k.son <= self.taze else None
        return d if d and (d[1] == "telefon" or t - k.yuz_son <= 2) else None


def panel_bilgisi(a: Analiz, boyut: tuple[int, int], t: float, fps: float) -> dict:
    """Panelin bir karede gösterdiği her şey. Kutular 0-1 arasıdır; kişi numarası yalnızca ekrandaki izdir, kimlik değildir."""
    Y, X = boyut
    kisiler = []
    for no, k in a.kisiler.items():
        if t - k.son > a.taze:
            continue
        yuz = t - k.yuz_son <= 2 and bool(k.duygu)
        o = np.mean(k.duygu, axis=0) if yuz else None
        durum, neden = a.durumu(k, t) or (None, "")
        kisiler.append({
            "no": no,
            "kutu": [round(float(v), 4) for v in k.kutu / [X, Y, X, Y]],
            "yuz_kutu": [round(float(v), 4) for v in np.array(k.yuz_kutu) / [X, Y, X, Y]] if t - k.yuz_son <= 2 else None,
            "yuz": yuz,
            "ifade": grupla(o).round(3).tolist() if yuz else None,  # panel altı ifade gösterir: korkmuş, şaşkınla birlikte
            "yorgun": round(k.yorgun, 3) if yuz and k.yorgun is not None else None,
            "durum": DURUMLAR.index(durum) if durum else None,
            "neden": neden,
            "bekleme": k.bekleme(t) if yuz else "",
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
            durum = [s[0] for k in a.kisiler.values() if (s := a.durumu(k, t))]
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
        durum = " · ".join(filter(None, a.durumu(k, t) or ("ölçülüyor",)))
        if t - k.yuz_son <= 2 and k.duygu:
            o = grupla(np.mean(k.duygu, axis=0))
            yorgun = "ölçülüyor" if k.yorgun is None else f"%{100 * k.yorgun:.0f}"
            s += [(x1 + 4, y1 + 4, f"{GRUP_ADLARI[int(o.argmax())]} %{100 * o.max():.0f}"), (x1 + 4, y1 + 32, f"yorgunluk: {yorgun}"), (x1 + 4, y1 + 60, f"durum: {durum}")]
        else:
            s.append((x1 + 4, y1 + 4, "yüz okunamıyor" if durum == "ölçülüyor" else f"durum: {durum}"))
    return yazi(kare, s, font)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--kaynak", default=os.environ.get("TAPO_URL"))
    p.add_argument("--yolo", default="yolo26x.pt", help="kişi bulma modeli (canli/yolo_karsilastir.py); ilk çalıştırmada indirilir")
    p.add_argument("--yolo-aralik", type=float, default=0.5, help="kişi bulma aralığı (sn)")
    p.add_argument("--duygu", type=Path, nargs="+", default=varsayilan(), help="birden çok model verilirse olasılıkları ortalanır")
    p.add_argument("--en-cok-yuz", type=int, default=8)
    p.add_argument("--cikti", type=Path, default=KOK / "veri" / "canli" / "dakika.csv")
    p.add_argument("--goster", action="store_true", help="panel yerine sade OpenCV penceresi")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--aeroclass", type=Path, default=os.environ.get("AEROCLASS_ENV"), help="AeroClass kişi sayım servisinin .env dosyası: sınıfın durumu uygulamaya gider")
    p.add_argument("--aeroclass-port", type=int, default=8091, help="uygulamadaki canlı görüntünün yerel ağ portu; 0 = görüntü gönderme")
    p.add_argument("--aeroclass-adres", default="", help="telefonun bağlanacağı adres (boş = otomatik: kameranın ağındaki IP), örn. http://192.168.137.1:8091")
    p = p.parse_args()
    ayar = None
    if p.aeroclass:
        from aeroclass import Ayarlar, ana_akis, gizle

        ayar = Ayarlar.oku(p.aeroclass)
        if not p.kaynak and ayar.kamera:
            p.kaynak = ana_akis(ayar.kamera)
            print("Kamera (AeroClass ayarlarından):", gizle(p.kaynak), flush=True)
    if not p.kaynak:
        raise SystemExit("Kamera adresi yok: --aeroclass <vision/.env> verin (RTSP_URL), TAPO_URL ortam değişkenini ayarlayın ya da --kaynak 0 yazın.")
    from matplotlib import font_manager
    from PIL import ImageFont

    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 22)
    kamera, dk = Kamera(p.kaynak), Dakika(p.cikti)
    a = Analiz(p.yolo, p.duygu, p.en_cok_yuz, p.yolo_aralik, bekle=kamera.dosya)
    print("Duygu modeli:", a.duygu.ad, "| çıkış:", "q" if p.goster else "Ctrl+C", flush=True)
    panel = None
    if not p.goster:
        import webbrowser

        panel = Panel(DURUMLAR, GRUP_ADLARI, {"kisi": Path(p.yolo).stem, "duygu": a.duygu.ad}, p.port)
        print("Panel:", panel.adres, flush=True)
        webbrowser.open(panel.adres)
    ac = sinif = None
    if ayar:
        from aeroclass import AeroClass

        ac = AeroClass(ayar, DURUMLAR, GRUP_ADLARI, {"kisi": Path(p.yolo).stem, "duygu": a.duygu.ad}, p.aeroclass_port, p.aeroclass_adres, str(p.kaynak))
        from sinif_servis import MODEL_YOLU, SinifServisi

        if MODEL_YOLU.is_file():
            try:
                sinif = SinifServisi(ayar)
            except (Exception, SystemExit) as e:  # sensör tarafındaki bir sorun kamerayı durdurmasın
                print(f"Sınıf durumu başlatılamadı: {e}", flush=True)
            if panel and sinif:
                panel.sinif = lambda: sinif.son
                panel.senaryo_goster = sinif.senaryo_goster
        else:
            print(f"Sınıf durumu modelleri yok ({MODEL_YOLU}); klima, sensör ve genel durum tahmini kapalı.", flush=True)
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
            bilgi = panel_bilgisi(a, kare.shape[:2], t, fps) if panel or ac else None
            if ac:
                ac.guncelle(kare, bilgi, fps)
            if panel:
                panel.guncelle(kare, bilgi)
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
        if ac:
            ac.kapat()
        if sinif:
            sinif.kapat()
        a.kapat()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

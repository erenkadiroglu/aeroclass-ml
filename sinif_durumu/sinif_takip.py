"""Gelen ölçümleri modellerin beklediği biçime getirir: 10 dakikalık ortalamalar, son 7 adım (yaklaşık 70 dakika).

Hüseyin'in `SinifTakip` sınıfının AeroClass düğümlerine uyarlanmış hâli. Kaynaklar:

| Modelin beklediği | Düğümdeki ölçüm |
|---|---|
| Ana sıcaklık | Sol DS18B20 (0,06 °C adım). DHT11 (0,1-1 °C adım) ana sensör olunca arıza modeli körleşiyor: README, "Sınıf durumu" |
| Yedek sıcaklık | Orta ve Sağ DHT11; ikisi de varsa ortalamaları |
| Nem | Orta DHT11, yoksa Sağ DHT11 |
| Kişi | Kamera |
| Dış hava | Open-Meteo (`hava.py`) |

DHT11'in fabrika sapması ±2 °C olabilir. Bu yüzden ana ve yedek sensör arasındaki kalıcı fark (`farklar`) ölçülüp çıkarılır.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

ADIM_SN, ADIM_SAYISI = 600, 7
SAKLA_SN = 2 * 86400
ANA, YEDEKLER, NEMLER = "sol_room_temp", ("orta_temp", "sag_temp"), ("orta_hum", "sag_hum")
TAZE_SN = {"kisi": 30 * 60, "dis_sicaklik": 2 * 3600, "dis_nem": 2 * 3600}
KALIBRE_EN_AZ, KALIBRE_KALICI = 6, 36  # ortak adım: 1 saatte geçici, 6 saatte kalıcı


class Takip:
    def __init__(self, farklar: dict[str, float] | None = None) -> None:
        self.farklar = dict(farklar or {})  # yedek adı → ana − yedek (°C)
        self.adimlar: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        self.son: dict[str, tuple[float, float]] = {}

    def ekle(self, t: float, ad: str, deger: float | None) -> None:
        """t: epoch sn. Düğüm ölçümleri 10 dakikalık adımlarda toplanır; kişi ve dış havada son değer tutulur."""
        if deger is None or not math.isfinite(deger):
            return
        if ad in TAZE_SN:
            if ad not in self.son or t >= self.son[ad][0]:
                self.son[ad] = (t, float(deger))
            return
        b = int(t // ADIM_SN)
        self.adimlar[b][ad].append(float(deger))
        for k in [k for k in self.adimlar if k < b - SAKLA_SN // ADIM_SN]:
            del self.adimlar[k]

    def _ortalama(self, adim: int, ad: str) -> float:
        v = self.adimlar.get(adim, {}).get(ad)
        return float(np.mean(v)) if v else math.nan

    def dizi(self, ad: str, bitis: int) -> np.ndarray | None:
        """`bitis` ile biten 7 adım. Aradaki tek boşluk komşularıyla doldurulur; fazlası varsa None."""
        v = np.array([self._ortalama(bitis - i, ad) for i in range(ADIM_SAYISI - 1, -1, -1)])
        bos = np.isnan(v)
        if bos[0] or bos[-1] or bos.sum() > 1:
            return None
        if bos.any():
            v[bos] = np.interp(np.where(bos)[0], np.where(~bos)[0], v[~bos])
        return v

    def yedek(self, bitis: int) -> tuple[np.ndarray | None, str]:
        """(yedek dizi, düzen). Düzen: "" iki yedek de var, "orta" ya da "sag" yalnız o düğüm."""
        d = {ad: v + self.farklar.get(ad, 0.0) for ad in YEDEKLER if (v := self.dizi(ad, bitis)) is not None}
        return (np.mean(list(d.values()), axis=0) if d else None), "" if len(d) != 1 else next(iter(d)).split("_")[0]

    def kalibre(self, adlar=YEDEKLER, en_az: int = KALIBRE_EN_AZ) -> dict[str, float]:
        """Son iki gündeki kalıcı farkı (ortanca) verilen yedekler için ölçer; `en_az` ortak adımı olmayan atlanır."""
        yeni = {}
        for ad in adlar:
            f = [self._ortalama(b, ANA) - self._ortalama(b, ad) for b in list(self.adimlar)]
            f = [x for x in f if math.isfinite(x)]
            if len(f) >= en_az:
                yeni[ad] = round(float(np.median(f)), 3)
        self.farklar |= yeni
        return yeni

    def girdi(self, simdi: float) -> tuple[dict, list[str], int]:
        """(model girdisi, eksikler, dolu adım sayısı). Adımlar biten son 10 dakikaya kadardır."""
        bitis = int(simdi // ADIM_SN) - 1
        s, (y, duzen) = self.dizi(ANA, bitis), self.yedek(bitis)
        n = next((v for ad in NEMLER if (v := self.dizi(ad, bitis)) is not None), None)
        eksik = [ad for ad, v in [("sicaklik", s), ("nem", n), ("yedek_sicaklik", y)] if v is None]
        eksik += [ad for ad, sure in TAZE_SN.items() if ad not in self.son or simdi - self.son[ad][0] > sure]
        dolu = 0  # sondan geriye kesintisiz dolu adım: "7 adımın kaçı tamam"
        while dolu < ADIM_SAYISI and math.isfinite(self._ortalama(bitis - dolu, ANA)):
            dolu += 1
        g = {"bitis": bitis * ADIM_SN, "sicaklik": s, "nem": n, "yedek": y, "duzen": duzen}
        return g | {k: self.son[k][1] for k in TAZE_SN if k not in eksik}, eksik, dolu

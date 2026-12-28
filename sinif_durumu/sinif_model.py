"""Sınıf durumu modelleri: klima (Extra Trees), sıcaklık sensörü arızası (One-Class SVM), genel durum (K-means).

Modeller ve kurallar Hüseyin'in çalışmasıdır; burada aynı hesap yalnızca numpy ile yapılır. scikit-learn'ün kayıt dosyası
(.joblib) sürüme bağlıdır (1.9.1 ile kaydedilen model 1.10'da açılmıyor) ve açılırken kod çalıştırabilir. Bu yüzden
modeller düz sayı dizileri olarak saklanır (`modeller/sinif_durumu.npz`, yazan: `donustur.py`; arıza modelini bizim sensörlere uyarlayan: `ariza_uyarla.py`).

Bütün ölçümler 10 dakikalık ortalamalardır; diziler eskiden yeniye sıralıdır ve en az son 7 değeri (1 saat) içerir.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
MODEL_YOLU = KOK / "modeller" / "sinif_durumu.npz"
KARARSIZ = 0.15  # klima olasılığı 0,5'e bu kadar yakınsa karar verilmez
AYNI_DEGER = 1e-9


class Modeller:
    def __init__(self, yol: str | Path = MODEL_YOLU) -> None:
        with np.load(yol, allow_pickle=False) as z:
            self.d = {k: z[k] for k in z.files}
        self.bilgi = json.loads(str(self.d.pop("bilgi")))
        self.klima_oznitelik: list[str] = self.bilgi["klima_oznitelik"]
        self.kume_oznitelik: list[str] = self.bilgi["kume_oznitelik"]
        self.kume_ad: list[str] = self.bilgi["kume_ad"]
        self.sicrama = float(self.bilgi["sicrama_C"])
        # Özgün kuralda 1 saat değişmeyen sensör her zaman şüphelidir (-1). `ariza_uyarla.py` bunu, yedek sensör en az
        # bu kadar (°C) oynadığı hâlde değişmemeye çevirir: kaba sensör sakin bir sınıfta zaten aynı değeri gösterir.
        self.sabit_hareket = float(self.bilgi.get("sabit_hareket_C", -1))

    # --- Extra Trees: 400 ağaç tek dizide; her ağaç kendi kökünden yaprağa iner ---
    def klima_olasilik(self, x: np.ndarray) -> np.ndarray:
        """x: (n, 13). Her satır için klimanın açık olma olasılığı."""
        x = np.atleast_2d(np.asarray(x, float)).astype(np.float32)  # scikit-learn eşikleri float32 öznitelikle karşılaştırır
        sol, sag, oz, esik = (self.d[f"klima_{k}"] for k in ("sol", "sag", "oznitelik", "esik"))
        n = np.tile(self.d["klima_kok"], (len(x), 1))
        satir = np.arange(len(x))[:, None]
        while (ic := sol[n] >= 0).any():
            v = x[satir, np.maximum(oz[n], 0)]
            n = np.where(ic, np.where(v <= esik[n], sol[n], sag[n]), n)
        return self.d["klima_acik"][n].mean(axis=1)

    def ariza_supheli(self, x: np.ndarray, ders: bool, duzen: str = "") -> np.ndarray:
        """x: (n, 3) fark, farkın değişimi, hareket oranı. True: One-Class SVM olağan dışı buluyor.

        duzen: "" iki yedek sensörün ortalaması, "orta" ya da "sag" yalnız o yedek (uyarlanmış modelde her biri ayrıdır)."""
        o = "ders" if ders else "dersdisi"
        if duzen and f"{o}_{duzen}_ort" in self.d:
            o = f"{o}_{duzen}"
        z = (np.atleast_2d(np.asarray(x, float)) - self.d[f"{o}_ort"]) / self.d[f"{o}_olcek"]
        u = ((z[:, None, :] - self.d[f"{o}_vektor"][None]) ** 2).sum(-1)
        return np.exp(-self.d[f"{o}_gama"] * u) @ self.d[f"{o}_agirlik"] + self.d[f"{o}_sabit"] <= 0

    def kume(self, x: np.ndarray) -> np.ndarray:
        """x: (n, 5). En yakın küme merkezinin sırası."""
        z = (np.atleast_2d(np.asarray(x, float)) - self.d["kume_ort"]) / self.d["kume_olcek"]
        return ((z[:, None, :] - self.d["kume_merkez"][None]) ** 2).sum(-1).argmin(1)


# ------------------------------------------------------------------------------------- kurallar (Hüseyin'in kodundan)
def klima_satiri(sicaklik, nem, dis_sicaklik: float, dis_nem: float, kisi: float, saat: float) -> list[float]:
    s, n = np.asarray(sicaklik, float), np.asarray(nem, float)
    d = [q for i in (1, 3, 6) for q in (s[-1] - s[-1 - i], n[-1] - n[-1 - i])]
    return [s[-1], n[-1], dis_sicaklik, dis_nem, s[-1] - dis_sicaklik, *d, kisi, saat]


def klima_karari(p: float) -> str:
    return "acik" if p > 0.5 + KARARSIZ else "kapali" if p < 0.5 - KARARSIZ else "kararsiz"


def ariza_satiri(s: np.ndarray, r: np.ndarray) -> list[float]:
    f = s - r
    return [f[-1], abs(f[-1] - f[-2]), np.log((s[-6:].std(ddof=1) + 0.01) / (r[-6:].std(ddof=1) + 0.01))]


def ariza(m: Modeller, sensor, referans, ders: bool, duzen: str = "") -> str | None:
    """Sıcaklık sensörü arızası: "sicrama", "sabit", "uyumsuz" ya da None (sağlam).

    sensor ve referans aynı sınıfı ölçen iki kaynaktır. Ani sıçrama hemen, diğerleri üst üste iki şüpheli ölçümde söylenir."""
    s, r = np.asarray(sensor, float), np.asarray(referans, float)
    f = s - r
    if abs(f[-1] - f[-2]) > m.sicrama:
        return "sicrama"

    def sabit(s, r) -> bool:
        return bool(np.ptp(s[-6:]) < AYNI_DEGER and np.ptp(r[-6:]) > m.sabit_hareket)

    def supheli(s, r) -> bool:
        return bool(sabit(s, r) or m.ariza_supheli([ariza_satiri(s, r)], ders, duzen)[0])

    if not (supheli(s, r) and supheli(s[:-1], r[:-1])):
        return None
    return "sabit" if sabit(s, r) else "uyumsuz"


def sinif_durumu(m: Modeller, kisi, sicaklik, nem, dis_sicaklik, dis_nem, saat, yedek, ders: bool = True, duzen: str = "") -> dict:
    """Sınıfta şu an ne oluyor? Sıcaklık sensörü arızalıysa klima ve genel durum söylenmez: ikisi de o ölçüme dayanır."""
    r = {"ariza": ariza(m, sicaklik, yedek, ders, duzen), "klima": None, "klima_p": None, "genel": None}
    if r["ariza"]:
        return r
    s, n = np.asarray(sicaklik, float), np.asarray(nem, float)
    r["klima_p"] = float(m.klima_olasilik([klima_satiri(s, n, dis_sicaklik, dis_nem, kisi, saat)])[0])
    r["klima"] = klima_karari(r["klima_p"])
    r["genel"] = m.kume_ad[int(m.kume([[s[-1], n[-1], dis_sicaklik, s[-1] - s[-7], kisi]])[0])]
    return r

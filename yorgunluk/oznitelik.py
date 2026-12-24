"""30 saniyelik pencerelerden yorgunluk öznitelikleri. Eğitim ve canlı kamera aynı fonksiyonları kullanır.

Göz açıklığı kişiden kişiye değişir. Bu yüzden EAR, o kişinin penceredeki açık-göz düzeyine (90. yüzdelik) bölünür.
Bu normalleştirme etikete ihtiyaç duymaz, dolayısıyla canlıda da aynen uygulanabilir.

Kırpma süresi, göz kısma gibi alışkanlıklar da kişiye özgüdür. Kişinin ilk 2 dakikası onun "normali" sayılır; model hem ölçümün
kendisini hem de normalden farkını görür (kalibre). Uyanıkta %10 yanlış alarmla yakalanan uykulu oranı
%51'den %60'a çıkar (yorgunluk/esik.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

PENCERE_SN = 30
KAYMA_SN = 15
NORMAL_SN = 120  # kişinin normalinin öğrenildiği süre
KAPALI_ESIK = 0.6  # açık göz düzeyinin %60'ının altı "kapalı"
ESNEME_MAR, ESNEME_SN = 0.5, 1.5
EN_AZ_YUZ = 0.6  # pencerenin en az %60'ında yüz görünmeli

ADLAR = [
    "ear_ort", "ear_std", "ear_p10", "perclos", "kirpma_dk", "kirpma_ort_sn", "kirpma_enuzun_sn", "goz_kapali_ort",
    "mar_ort", "mar_std", "esneme_sn_orani", "cene_ort", "pitch_ort", "pitch_std", "yaw_std", "roll_std", "bas_hareketi",
]  # fmt: skip


# Modelin kullandıkları. Çıkarılan 6 ölçüm uykudan çok ortama göre değişiyor (konuşma, kamera, oturuş): model yeni bir ortamda
# uyanık kişilere de "uykulu" diyordu (yorgunluk/esik.py). Çıkarılınca RLDD başarısı düşmüyor, yanlış alarm azalıyor.
SECILI = [
    "ear_std", "perclos", "kirpma_dk", "kirpma_ort_sn", "kirpma_enuzun_sn", "goz_kapali_ort", "esneme_sn_orani", "cene_ort",
    "pitch_ort", "pitch_std", "yaw_std",
]  # fmt: skip
KARAR_PENCERE = 3  # karar, art arda 3 pencerenin (1 dakika) ortalamasıyla verilir
KOLONLAR = [*SECILI, *[f"{o}_fark" for o in SECILI]]


def kalibre(p: pd.DataFrame, normal: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Ölçümler + kişinin normalinden fark. normal: tek kişi için satır, çok kişi için p ile aynı sırada tablo."""
    x = p[SECILI].reset_index(drop=True)
    return pd.concat([x, (x - np.asarray(normal[SECILI], dtype=float)).add_suffix("_fark")], axis=1)


class Kirp(TransformerMixin, BaseEstimator):
    """Eğitimde görülen %2-%98 aralığının dışını sınıra çeker: tek bir uzun esneme olasılığı %99'a fırlatamaz."""

    def fit(self, X, y=None):
        self.alt_, self.ust_ = np.percentile(np.asarray(X, float), [2, 98], axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, float), self.alt_, self.ust_)


def _surekli(maske: np.ndarray, dt: float) -> np.ndarray:
    """True olan kesintisiz parçaların süreleri (sn)."""
    d = np.diff(np.concatenate(([0], maske.astype(int), [0])))
    return (np.flatnonzero(d == -1) - np.flatnonzero(d == 1)) * dt


def pencere_oznitelik(p: pd.DataFrame) -> list[float] | None:
    if len(p) < 30 or p.yuz.mean() < EN_AZ_YUZ:
        return None
    dt = float(np.median(np.diff(p.t)))
    q = p[p.yuz > 0]
    acik = np.percentile(q.ear, 90)
    e = q.ear.values / (acik + 1e-6)
    kapanma = _surekli(e < KAPALI_ESIK, dt)
    esneme = _surekli(q.mar.values > ESNEME_MAR, dt)
    dakika = len(q) * dt / 60
    # Baş açılarının mutlak değeri kamera yerleşimine bağlıdır; eğim, pencerenin kendi medyanına göre ölçülür.
    pitch = q.pitch.values - np.median(q.pitch)
    hareket = np.abs(np.diff(q[["yaw", "pitch", "roll"]].values, axis=0)).sum(1)
    return [
        e.mean(), e.std(), np.percentile(e, 10), (e < KAPALI_ESIK).mean(), len(kapanma) / dakika,
        kapanma.mean() if len(kapanma) else 0.0, kapanma.max() if len(kapanma) else 0.0, q.goz_kapali.mean(),
        q.mar.mean(), q.mar.std(), esneme[esneme >= ESNEME_SN].sum() / (len(q) * dt), q.cene_acik.mean(),
        np.abs(pitch).mean(), pitch.std(), q.yaw.std(), q.roll.std(), float(np.median(hareket) / dt),
    ]  # fmt: skip


def pencereler(d: pd.DataFrame) -> pd.DataFrame:
    satir = []
    for bas in np.arange(0, max(d.t.max() - PENCERE_SN, 0) + 1, KAYMA_SN):
        o = pencere_oznitelik(d[(d.t >= bas) & (d.t < bas + PENCERE_SN)])
        if o is not None:
            satir.append([bas, *o])
    return pd.DataFrame(satir, columns=["bas", *ADLAR])

"""Sınıf durumu modellerini gerçek CESI verisinde ölçer: python sinif_durumu/degerlendir.py

Hüseyin'in model ayarları aynen kullanılır; ayar seçilmez. Her satır, kendi GÜNÜNÜ eğitimde görmemiş bir modelle tahmin
edilir (10 dakikalık komşu satırlar neredeyse aynı olduğu için rastgele bölme sonucu şişirir; fark tabloda durur).
Tablolar: sonuclar/sinif_durumu/
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from ariza_uyarla import (
    ANA,
    DS18B20_C,
    SABIT_HAREKET_C,
    YEDEKLER,
    alarm,
    cift,
    egit,
    egitim_satirlari,
    oznitelik,
    sicakliklar,
)
from cesi import KOK, KUME_OZNITELIK, OZNITELIK, ders_satirlari, klima_satirlari, oku
from joblib import Parallel, delayed
from sinif_model import KARARSIZ, Modeller
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    adjusted_rand_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler

CIKTI = KOK / "sonuclar" / "sinif_durumu"


def agac():
    return ExtraTreesClassifier(400, min_samples_leaf=5, max_features=None, class_weight="balanced", n_jobs=-1, random_state=0)


def olcum(ad: str, y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p, float)
    t, emin = p > 0.5, np.abs(p - 0.5) > KARARSIZ
    return {
        "Yöntem": ad, "Satır": len(y), "Doğruluk": (t == y).mean(), "Dengeli doğruluk": balanced_accuracy_score(y, t),
        "Kesinlik": precision_score(y, t, zero_division=0), "Duyarlılık": recall_score(y, t), "F1": f1_score(y, t, zero_division=0),
        "AUC": roc_auc_score(y, p), "Kararsız": 1 - emin.mean(), "Kararlı satırda doğruluk": (t == y)[emin].mean(),
    }  # fmt: skip


def capraz(X, y, grup, bolme, *testler) -> list[np.ndarray]:
    """Her satırın, kendi grubunu görmemiş modelle tahmini. `testler`: aynı satırların başka sensörle ölçülmüş hâlleri."""
    testler = testler or (X,)
    p = [np.zeros(len(y)) for _ in testler]
    for a, b in bolme.split(X, y, grup):
        m = agac().fit(X[a], y[a])
        for q, t in zip(p, testler, strict=True):
            q[b] = m.predict_proba(t[b])[:, 1]
    return p


def bizim_sensorler(c: pd.DataFrame) -> pd.DataFrame:
    """6 sensörün ortalaması yerine tek sensör: DS18B20 adımında pencere tarafı sıcaklığı, sınıfın ortasından tam sayı nem."""
    q = c.copy()
    q["ic_sicaklik_C"] = (c[f"sicaklik_{ANA}_C"] / DS18B20_C).round() * DS18B20_C
    q["ic_nem_yuzde"] = c["nem_F98_yuzde"]
    q["ic_dis_fark"] = q.ic_sicaklik_C - q.dis_sicaklik_C
    for i, ad in [(1, "10dk"), (3, "30dk"), (6, "60dk")]:
        q[f"sicaklik_degisim_{ad}"], q[f"nem_degisim_{ad}"] = q.ic_sicaklik_C.diff(i), q.ic_nem_yuzde.diff(i)
    return q


def klima_tablosu(c: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(karşılaştırma tablosu, panelde oynatılan gün gün tahminler)"""
    k, d = klima_satirlari(c), ders_satirlari(c)
    X, y, gun = k[OZNITELIK].values, k.klima_acik.values, k.gun.values
    hafta = k.index.to_period("W").astype(str).values
    gb = GroupKFold(5)
    gun_p, bizim_p = capraz(X, y, gun, gb, X, bizim_sensorler(c).loc[k.index, OZNITELIK].values)
    disi = d.drop(k.index)
    m, b = Modeller(), bizim_sensorler(c).loc[k.index]
    gunler = pd.DataFrame({"gun": k.gun, "dk": (k.saat * 60).round().astype(int), "kisi": k.kisi_sayisi, "sicaklik": b.ic_sicaklik_C.round(1), "dis": k.dis_sicaklik_C.round(1), "klima": y, "olasilik": bizim_p.round(3), "genel": [m.kume_ad[i] for i in m.kume(b[KUME_OZNITELIK].values)]})  # fmt: skip
    return pd.DataFrame([
        olcum("Hep kapalı de (öğrenmesiz)", y, np.zeros(len(y))),
        olcum("Kişi sayısı > 12 ise açık (öğrenmesiz)", y, k.kisi_sayisi > 12),
        olcum("Extra Trees, gün bazlı", y, gun_p),
        olcum("Extra Trees, gün bazlı, bizim sensör düzeni", y, bizim_p),
        olcum("Extra Trees, hafta bazlı", y, capraz(X, y, hafta, gb)[0]),
        olcum("Extra Trees, rastgele bölme (şişirilmiş, karşılaştırma için)", y, capraz(X, y, None, KFold(5, shuffle=True, random_state=0))[0]),
        olcum("Extra Trees, eğitimden çıkarılan dönem", disi.klima_acik, agac().fit(X, y).predict_proba(disi[OZNITELIK].values)[:, 1]),
    ]), gunler  # fmt: skip


def ariza_satiri(ad: str, t, ders, gun, egitim, testler: dict, sabit_hareket: float) -> list[dict]:
    """Sağlam sensörde yanlış alarm ve koridordaki gerçek sensörü (F96) sınıfınkinin yerine koyunca yakalama; gün bazlı."""
    supheli = {k: np.zeros(len(t), bool) for k in testler}
    ozn = {k: oznitelik(*cift(t, *q)).fillna(0).values for k, q in testler.items()}
    for v in (True, False):
        i = np.flatnonzero(ders == v)
        for a, b in GroupKFold(5).split(i, groups=gun[i]):
            sec = np.zeros(len(t), bool)
            sec[i[a]] = True
            z, m = egit(egitim(t, sec))
            for k in testler:
                supheli[k][i[b]] = m.predict(z.transform(ozn[k][i[b]])) < 0
    al = {k: alarm(supheli[k], *cift(t, *q), sabit_hareket) for k, q in testler.items()}
    r = []
    for k in [k for k in testler if not k.endswith("|koridor")]:
        kor = al[f"{k}|koridor"]
        r.append({"Model": ad, "Yedek sensörün adımı": k, "Yanlış alarm, ders saati": al[k][ders].mean(), "Yanlış alarm, ders dışı": al[k][~ders].mean(), "Koridor sensörünü yakalama, ders saati": kor[ders].mean(), "Koridor sensörünü yakalama, ders dışı": kor[~ders].mean()})  # fmt: skip
    return r


def ariza_tablosu(c: pd.DataFrame) -> pd.DataFrame:
    t = sicakliklar(c)
    ders, gun, y = c.ders[t.index].values, c.gun[t.index].values, YEDEKLER[""]
    adimlar = {"0,01 °C (özgün)": (None, None), "0,1 °C": (DS18B20_C, 0.1), "0,5 °C": (DS18B20_C, 0.5), "1 °C": (DS18B20_C, 1.0)}

    def testler(adlar, yedek=y):
        return {f"{k}{ek}": (s, yedek, *adimlar[k]) for k in adlar for ek, s in [("", ANA), ("|koridor", "F96")]}

    def ozgun(t, sec):
        return oznitelik(*cift(t, ANA, y, None, None))[sec].dropna().values

    def uyarlanmis(yedek):
        return lambda t, sec: egitim_satirlari(t, sec, yedek)

    kaba = list(adimlar)[1:]
    isler = [
        ("Özgün hassasiyetle eğitim", ozgun, testler(adimlar), -1),
        ("Bizim sensörlere uyarlanmış", uyarlanmis(y), testler(kaba), SABIT_HAREKET_C),
        ("Uyarlanmış, yalnız Orta yedek", uyarlanmis(YEDEKLER["orta"]), testler(kaba, YEDEKLER["orta"]), SABIT_HAREKET_C),
        ("Uyarlanmış, yalnız Sağ yedek", uyarlanmis(YEDEKLER["sag"]), testler(kaba, YEDEKLER["sag"]), SABIT_HAREKET_C),
    ]
    r = Parallel(4)(delayed(ariza_satiri)(ad, t, ders, gun, e, q, h) for ad, e, q, h in isler)
    return pd.DataFrame([x for q in r for x in q])


def kume_tablosu(c: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = ders_satirlari(c)
    X = StandardScaler().fit_transform(d[KUME_OZNITELIK])
    r = []
    for k in range(2, 11):
        e = [KMeans(k, n_init=5, random_state=t).fit(X) for t in range(5)]
        ari = np.mean([adjusted_rand_score(e[0].labels_, q.labels_) for q in e[1:]])
        r.append({"k": k, "Silhouette": silhouette_score(X, e[0].labels_), "Inertia": e[0].inertia_, "Tohumlar arası uyum (ARI)": ari})
    son = d.groupby(KMeans(7, n_init=20, random_state=0).fit(X).labels_)[KUME_OZNITELIK]
    m = son.mean()
    m.insert(0, "Satır", son.size())
    return pd.DataFrame(r), m


if __name__ == "__main__":
    CIKTI.mkdir(parents=True, exist_ok=True)
    c = oku()
    klima, gunler = klima_tablosu(c)
    gunler.to_csv(CIKTI / "klima_gunler.csv", index=False)
    ariza = ariza_tablosu(c)
    kume, ozet = kume_tablosu(c)
    for ad, t in [("klima", klima), ("ariza", ariza), ("kume", kume), ("kume_ozet", ozet)]:
        t.round(4).to_csv(CIKTI / f"{ad}.csv", index=False)
        print(f"\n{ad}\n{t.round(3).to_string(index=False)}")

"""Yüz vektörleri (yorgunluk/derin_oznitelik.py) yorgunluk modeline bir şey katıyor mu? Seçim test kişilerine bakmadan yapılır.

Pencereler göz ölçümleriyle aynıdır (30 sn, 15 sn arayla). Pencerenin vektörü, içindeki saniyelerin ortalamasıdır; kişinin normali,
göz ölçümlerinde olduğu gibi üçüncü kaydının ("az dikkatli") ilk 2 dakikasıdır. Adaylar:

1. Mevcut model: 11 göz ve baş ölçümü + normalden farkı, oylama (LR+RF+SVM).
2. Yüz vektörü: vektör ve normalden farkı -> ölçekleme -> PCA (eğitim kişilerinde öğrenilir) -> lojistik regresyon.
3. İkisinin olasılık ortalaması.
4. Mevcut ölçümler + 7 ifade olasılığı (ve normalden farkı), oylama.

Her dış katta yalnızca eğitim kişileriyle, iç döngüde (kişiler ayrı) ROC-AUC'si en yüksek aday seçilir; seçilen aday dış katın hiç
görülmemiş kişilerinde sınanır. Tablo her adayın dış kat sonucunu da verir; seçimde kullanılmaz.

    python yorgunluk/derin_degerlendir.py --olcum veri/rldd_olcum --derin veri/rldd_derin
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from egit import CIKTI, bir_dakika, oylama, yukle
from oznitelik import NORMAL_SN, PENCERE_SN, SECILI, pencereler

def vektorler(olcum: Path, derin: Path, t: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """t ile aynı sırada: (pencere vektörü, normal vektör, pencere ifade olasılığı, normal ifade olasılığı)."""
    pv, pi, nv, ni, normal = [], [], [], [], {}
    for y in sorted(olcum.rglob("kat*_kisi*_durum*.csv.gz")):
        z = np.load(derin / y.name.replace(".csv.gz", ".npz"))
        zt, zv, zo = z["t"], z["vektor"].astype(np.float32), z["olasilik"].astype(np.float32)
        kisi = y.name.split("_kisi")[1].split("_durum")[0].split("p")[0]
        if "_durum5" in y.name and kisi not in normal:
            m = zt < NORMAL_SN
            normal[kisi] = (zv[m].mean(0), zo[m].mean(0))
        for bas in pencereler(pd.read_csv(y)).bas:
            m = (zt >= bas) & (zt < bas + PENCERE_SN)
            m = m if m.any() else np.ones(len(zt), bool)  # yüzü bu pencerede hiç yakalanmamışsa videonun ortalaması
            pv.append(zv[m].mean(0))
            pi.append(zo[m].mean(0))
    assert len(pv) == len(t), "pencereler egit.yukle ile aynı sırada olmalı"
    for k in t.kisi:
        n = normal.get(k, (np.full(zv.shape[1], np.nan), np.full(7, np.nan)))
        nv.append(n[0])
        ni.append(n[1])
    return np.array(pv), np.array(nv), np.array(pi), np.array(ni)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--olcum", type=Path, required=True)
    a.add_argument("--derin", type=Path, required=True)
    a = a.parse_args()
    t0, normal = yukle(a.olcum)
    pv, nv, pi, ni = vektorler(a.olcum, a.derin, t0)
    sec = ((t0.durum != 5) & t0.kisi.isin(normal.index)).values
    t, pv, nv, pi, ni = t0[sec].reset_index(drop=True), pv[sec], nv[sec], pi[sec], ni[sec]
    y, kn = (t.durum == 10).values.astype(int), normal.loc[t.kisi].reset_index(drop=True)
    olcum = t[SECILI].reset_index(drop=True)
    X_eski = pd.concat([olcum, (olcum - kn[SECILI].values).add_suffix("_fark")], axis=1).values
    X_vek = np.hstack([pv, pv - nv])
    X_ifade = np.hstack([X_eski, pi, pi - ni])

    def vek_modeli(c: float):
        return make_pipeline(StandardScaler(), PCA(32, random_state=0), LogisticRegression(C=c, max_iter=3000, class_weight="balanced"))

    def adaylar() -> dict:
        return {
            "Mevcut (göz ve baş ölçümleri)": [(oylama(), X_eski)],
            "Yüz vektörü (C=0,01)": [(vek_modeli(0.01), X_vek)],
            "Yüz vektörü (C=0,1)": [(vek_modeli(0.1), X_vek)],
            "Mevcut + yüz vektörü, olasılık ortalaması": [(oylama(), X_eski), (vek_modeli(0.01), X_vek)],
            "Mevcut ölçümler + ifade olasılıkları": [(oylama(), X_ifade)],
        }

    def tahmin(parcalar, e, d) -> np.ndarray:
        return np.mean([clone(m).fit(X[e], y[e]).predict_proba(X[d])[:, 1] for m, X in parcalar], axis=0)

    dis = {ad: np.zeros(len(t)) for ad in adaylar()}
    secilen, secim = np.zeros(len(t)), []
    for k in sorted(t.kat.unique()):
        e, d = np.flatnonzero(t.kat != k), np.flatnonzero(t.kat == k)
        ic = {}
        for ad, parcalar in adaylar().items():
            s = np.zeros(len(e))
            for ie, idd in GroupKFold(4).split(e, y[e], t.kisi.values[e]):
                s[idd] = tahmin(parcalar, e[ie], e[idd])
            ic[ad] = roc_auc_score(y[e], s)
            dis[ad][d] = tahmin(parcalar, e, d)
        en = max(ic, key=ic.get)
        secilen[d] = dis[en][d]
        secim.append({"Dış kat": k, "Seçilen": en, **{f"İç AUC: {x}": round(v, 4) for x, v in ic.items()}})
        print(secim[-1], flush=True)

    def olc(ad: str, s: np.ndarray) -> dict:
        return {"Model": ad, "Doğruluk": accuracy_score(y, s > 0.5), "F1 (macro)": f1_score(y, s > 0.5, average="macro"), "ROC-AUC": roc_auc_score(y, s),
                "1 dk doğruluk": accuracy_score(y, bir_dakika(s, t) > 0.5), "1 dk ROC-AUC": roc_auc_score(y, bir_dakika(s, t))}  # fmt: skip

    sonuc = pd.DataFrame([olc(ad, s) for ad, s in dis.items()] + [olc("İç döngüde seçilen (raporlanan)", secilen)])
    r, kisiler, fark = np.random.default_rng(0), t.kisi.unique(), []
    yer = {kk: np.flatnonzero(t.kisi.values == kk) for kk in kisiler}
    eski = dis["Mevcut (göz ve baş ölçümleri)"]
    for _ in range(2000):
        i = np.concatenate([yer[kk] for kk in r.choice(kisiler, len(kisiler))])
        fark.append(roc_auc_score(y[i], secilen[i]) - roc_auc_score(y[i], eski[i]))
    print(sonuc.round(3).to_string(index=False), f"\nSeçilenin mevcuttan AUC farkı %95: {np.percentile(fark, 2.5):+.3f} / {np.percentile(fark, 97.5):+.3f}")
    sonuc.round(3).to_csv(CIKTI / "derin.csv", index=False)
    pd.DataFrame(secim).to_csv(CIKTI / "derin_secim.csv", index=False)


if __name__ == "__main__":
    main()

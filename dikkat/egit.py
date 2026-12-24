"""Dikkat sınıflandırması: 10 saniyelik klipte kişinin ilgisi düşük mü? (4. hafta modelleri, DAiSEE)

Kümeler veri setinin kendi kişi bazlı ayrımıdır: eğitim, doğrulama ve test kişileri birbirinden farklıdır.
Ayarlar eğitim kişileri içinde GroupKFold ile, model ve karar eşiği doğrulama kümesiyle seçilir; teste bir kez bakılır.
Düşük ilgi klipleri azdır (%6). Yapay örnek üretilmez, sınıf ağırlığı kullanılır; bu yüzden ana ölçüt doğruluk değil ROC-AUC'dir.

    python dikkat/egit.py --veri veri/daisee
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from oznitelik import ADLAR, pencere_oznitelik

KOK = Path(__file__).resolve().parents[1]
CIKTI = KOK / "sonuclar" / "dikkat"
TOHUM = 42


def o(m):
    return make_pipeline(StandardScaler(), m)


MODELLER = {
    "Hiç öğrenmeyen": (DummyClassifier(strategy="prior"), {}),
    "Naive Bayes": (o(GaussianNB()), {}),
    "Lojistik regresyon": (o(LogisticRegression(max_iter=3000, class_weight="balanced")), {"logisticregression__C": [0.001, 0.01, 0.1]}),
    "KNN": (o(KNeighborsClassifier()), {"kneighborsclassifier__n_neighbors": [25, 75, 151]}),
    "Karar ağacı": (DecisionTreeClassifier(class_weight="balanced", random_state=TOHUM), {"max_depth": [3, 5], "min_samples_leaf": [20, 60]}),
    "Random Forest": (RandomForestClassifier(300, class_weight="balanced_subsample", random_state=TOHUM), {"min_samples_leaf": [5, 20], "max_features": ["sqrt", 0.2]}),
    "SVM (RBF)": (o(SVC(class_weight="balanced", cache_size=500)), {"svc__C": [0.1, 1], "svc__gamma": ["scale", 0.001]}),
    "Oylama (LR+RF)": (VotingClassifier([
        ("lr", o(LogisticRegression(max_iter=3000, class_weight="balanced"))),
        ("rf", RandomForestClassifier(300, class_weight="balanced_subsample", random_state=TOHUM)),
    ], voting="soft"), {"lr__logisticregression__C": [0.001, 0.01], "rf__min_samples_leaf": [20]}),
}


def yukle(klasor: Path) -> pd.DataFrame:
    e, z = pd.read_csv(klasor / "etiket.csv", dtype={"klip": str, "kisi": str}), np.load(klasor / "olcum.npz")
    oz = [pencere_oznitelik(z[k]) for k in e.klip]
    var = np.array([x is not None for x in oz])
    print("Klip:", len(e), "| yüz okunamadığı için atılan:", int((~var).sum()))
    X = pd.DataFrame([x for x in oz if x is not None], columns=ADLAR)
    return pd.concat([e[var].reset_index(drop=True), X], axis=1).assign(dusuk=lambda d: (d.Engagement <= 1).astype(int))


def skor(m, X) -> np.ndarray:
    return m.decision_function(X) if hasattr(m, "decision_function") else m.predict_proba(X)[:, 1]


def esik_sec(y, s) -> float:
    """Doğrulama kümesinde dengeli doğruluğu en yüksek yapan eşik."""
    aday = np.unique(np.quantile(s, np.linspace(0.02, 0.98, 97)))
    return float(aday[np.argmax([balanced_accuracy_score(y, s > t) for t in aday])])


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--veri", type=Path, required=True)
    a = a.parse_args()
    CIKTI.mkdir(parents=True, exist_ok=True)
    d = yukle(a.veri)
    print(d.groupby("kume").agg(klip=("klip", "size"), kisi=("kisi", "nunique"), dusuk=("dusuk", "sum")).to_string(), flush=True)
    e, v, t = (d[d.kume == k] for k in ("egitim", "dogrulama", "test"))
    satir, modeller = [], {}
    for ad, (m, izgara) in MODELLER.items():
        g = GridSearchCV(m, izgara, scoring="roc_auc", cv=GroupKFold(5), n_jobs=-1).fit(e[ADLAR], e.dusuk, groups=e.kisi).best_estimator_
        sv, st = skor(g, v[ADLAR]), skor(g, t[ADLAR])
        esik = esik_sec(v.dusuk, sv)
        p = (st > esik).astype(int)
        modeller[ad] = (g, esik)
        satir.append({
            "Model": ad, "Doğrulama AUC": roc_auc_score(v.dusuk, sv), "Test ROC-AUC": roc_auc_score(t.dusuk, st), "Dengeli doğruluk": balanced_accuracy_score(t.dusuk, p),
            "Kesinlik (düşük)": precision_score(t.dusuk, p, zero_division=0), "Hassasiyet (düşük)": recall_score(t.dusuk, p), "Doğruluk": accuracy_score(t.dusuk, p),
            "F1 (macro)": f1_score(t.dusuk, p, average="macro"), "Ortalama kesinlik": average_precision_score(t.dusuk, st),
        })  # fmt: skip
        print({k: round(x, 3) if isinstance(x, float) else x for k, x in satir[-1].items()}, flush=True)
    sonuc = pd.DataFrame(satir).round(3)
    sonuc.to_csv(CIKTI / "modeller.csv", index=False)
    secilen = sonuc.loc[sonuc["Doğrulama AUC"].idxmax(), "Model"]
    m, esik = modeller[secilen]
    st = skor(m, t[ADLAR])
    np.savetxt(CIKTI / "hata_matrisi.csv", confusion_matrix(t.dusuk, st > esik), fmt="%d", delimiter=",")

    # Test AUC'sinin belirsizliği: klipler değil kişiler yeniden örneklenir (aynı kişinin klipleri birbirine benzer).
    r, kisi, auc = np.random.default_rng(TOHUM), t.kisi.unique(), []
    yer = {k: np.flatnonzero(t.kisi.values == k) for k in kisi}
    for _ in range(2000):
        i = np.concatenate([yer[k] for k in r.choice(kisi, len(kisi))])
        if 0 < t.dusuk.values[i].sum() < len(i):
            auc.append(roc_auc_score(t.dusuk.values[i], st[i]))
    alt, ust = np.percentile(auc, [2.5, 97.5])
    print(f"Seçilen (doğrulamaya göre): {secilen} | test AUC %95 aralık {alt:.3f}-{ust:.3f}")
    pd.DataFrame([{"secilen": secilen, "auc_alt": round(alt, 3), "auc_ust": round(ust, 3)}]).to_csv(CIKTI / "secilen.csv", index=False)
    # Canlı eşik: doğrulama kümesinde, ilgisi yüksek kliplerin en çok %10'u yanlışlıkla "dağınık" sayılsın.
    canli = float(np.quantile(skor(m, v[ADLAR])[v.dusuk == 0], 0.9))
    ozet = []
    for ad, sinir in (("dengeli", esik), ("canlı", canli)):
        p = st > sinir
        ozet.append({"Eşik": ad, "Yakalanan düşük ilgi": p[t.dusuk == 1].mean(), "Yanlış alarm": p[t.dusuk == 0].mean(), "Kesinlik": precision_score(t.dusuk, p), "Dengeli doğruluk": balanced_accuracy_score(t.dusuk, p)})
    print(pd.DataFrame(ozet).round(3).to_string(index=False))
    pd.DataFrame(ozet).round(3).to_csv(CIKTI / "esikler.csv", index=False)
    joblib.dump({"model": m, "ad": secilen, "esik": canli, "oznitelikler": ADLAR}, KOK / "modeller" / "dikkat.joblib")


if __name__ == "__main__":
    main()

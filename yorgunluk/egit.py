"""Yorgunluk sınıflandırması: Naive Bayes, lojistik regresyon, KNN, karar ağacı, Random Forest, SVM (4. hafta).

Test, UTA-RLDD'nin kendi katlarıyla yapılır (Kaggle kopyasında 4 kat, 48 kişi): her turda test edilen kişiler eğitimde hiç yoktur.
İç döngüde GridSearchCV de kişileri ayırır (GroupKFold).

    python yorgunluk/egit.py --olcum veri/rldd_olcum
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from oznitelik import ADLAR, pencereler

KOK = Path(__file__).resolve().parents[1]
CIKTI = KOK / "sonuclar" / "yorgunluk"
TOHUM = 42


def o(m):
    return make_pipeline(StandardScaler(), m)


MODELLER = {
    "Hiç öğrenmeyen": (DummyClassifier(), {}),
    "Naive Bayes": (o(GaussianNB()), {}),
    "Lojistik regresyon": (o(LogisticRegression(max_iter=2000, class_weight="balanced")), {"logisticregression__C": [0.01, 0.1, 1]}),
    "KNN": (o(KNeighborsClassifier()), {"kneighborsclassifier__n_neighbors": [15, 41, 81]}),
    "Karar ağacı": (DecisionTreeClassifier(class_weight="balanced", random_state=TOHUM), {"max_depth": [3, 5, 8]}),
    "Random Forest": (RandomForestClassifier(300, class_weight="balanced", random_state=TOHUM), {"max_depth": [5, 10, None], "min_samples_leaf": [5, 20]}),
    "SVM (RBF)": (o(SVC(class_weight="balanced", cache_size=500)), {"svc__C": [0.3, 1, 10], "svc__gamma": ["scale", 0.01]}),
}


def yukle(klasor: Path) -> pd.DataFrame:
    parca = []
    for y in sorted(klasor.rglob("kat*_kisi*_durum*.csv.gz")):
        kat, kisi, durum = re.match(r"kat(\d+)_kisi(.+?)(?:p\d)?_durum(\d+)", y.name).groups()
        p = pencereler(pd.read_csv(y))
        parca.append(p.assign(kat=int(kat), kisi=kisi, durum=int(durum)))
    if not parca:
        raise SystemExit(f"Ölçüm dosyası yok: {klasor}")
    return pd.concat(parca, ignore_index=True)


def skor(m, X) -> np.ndarray:
    return m.decision_function(X) if hasattr(m, "decision_function") else m.predict_proba(X)[:, 1]


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--olcum", type=Path, required=True)
    a = a.parse_args()
    CIKTI.mkdir(parents=True, exist_ok=True)
    t = yukle(a.olcum)
    print("Pencere:", len(t), "| kişi:", t.kisi.nunique(), "| kat:", sorted(t.kat.unique()), flush=True)
    print(t.groupby("durum").size().to_dict())
    ikili = t[t.durum != 5].reset_index(drop=True)
    X, y = ikili[ADLAR], (ikili.durum == 10).astype(int)
    tahmin, satir = ikili[["kat", "kisi", "durum", "bas"]].copy(), []
    for ad, (model, izgara) in MODELLER.items():
        p, s = np.zeros(len(ikili), int), np.zeros(len(ikili))
        for k in sorted(ikili.kat.unique()):
            e, test = (ikili.kat != k).values, (ikili.kat == k).values
            g = GridSearchCV(model, izgara, scoring="f1_macro", cv=GroupKFold(4), n_jobs=-1).fit(X[e], y[e], groups=ikili.kisi[e])
            p[test], s[test] = g.predict(X[test]), skor(g, X[test])
        tahmin[ad] = p
        # Video sonucu: pencerelerin çoğunluk oyu
        v = pd.DataFrame({"kisi": ikili.kisi, "durum": y, "p": p}).groupby(["kisi", "durum"]).p.mean().reset_index()
        katlar = [accuracy_score(y[ikili.kat == k], p[ikili.kat == k]) for k in sorted(ikili.kat.unique())]
        satir.append({"Model": ad, "Kesinlik": precision_score(y, p, average="macro", zero_division=0), "Hassasiyet": recall_score(y, p, average="macro"), "Doğruluk": accuracy_score(y, p), "Katlar arası sapma": np.std(katlar), "F1 (macro)": f1_score(y, p, average="macro"), "ROC-AUC": roc_auc_score(y, s), "Video doğruluğu": accuracy_score(v.durum, v.p > 0.5)})
        np.savetxt(CIKTI / f"hata_matrisi_{len(satir) - 1}.csv", confusion_matrix(y, p), fmt="%d", delimiter=",")
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in satir[-1].items()}, flush=True)
    sonuc = pd.DataFrame(satir).round(3)
    sonuc.to_csv(CIKTI / "modeller.csv", index=False)
    tahmin.to_csv(CIKTI / "tahminler.csv", index=False)

    # Canlı kullanım için model: tüm kişilerle yeniden eğitilir; raporlanan başarı yukarıdaki kişi bazlı testten gelir.
    rf_ayar = GridSearchCV(*MODELLER["Random Forest"], scoring="f1_macro", cv=GroupKFold(5), n_jobs=-1).fit(X, y, groups=ikili.kisi)
    joblib.dump({"model": rf_ayar.best_estimator_, "oznitelikler": ADLAR}, KOK / "modeller" / "yorgunluk_rf.joblib")
    pd.Series(rf_ayar.best_estimator_.feature_importances_, ADLAR).sort_values(ascending=False).round(4).to_csv(CIKTI / "oznitelik_onemi.csv", header=["onem"])
    b = PCA(2).fit_transform(StandardScaler().fit_transform(X))
    ikili.assign(pc1=b[:, 0], pc2=b[:, 1])[["kisi", "durum", "pc1", "pc2"]].round(3).to_csv(CIKTI / "pca.csv", index=False)


if __name__ == "__main__":
    main()

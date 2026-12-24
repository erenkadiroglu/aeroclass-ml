"""Yorgunluk sınıflandırması: Naive Bayes, lojistik regresyon, KNN, karar ağacı, Random Forest, SVM (4. hafta) ve oylama.

Test, UTA-RLDD'nin kendi katlarıyla yapılır (Kaggle kopyasında 4 kat, 48 kişi): her turda test edilen kişiler eğitimde hiç yoktur.
İç döngüde GridSearchCV de kişileri ayırır (GroupKFold).

Kişinin normali, veri setindeki üçüncü kaydının ("az dikkatli", durum 5) ilk 2 dakikasından alınır. Uyanık kaydın kendisinden alınsaydı
aynı çekimin ışığı ve oturuşu cevabı ele verir, sonuç şişerdi. Canlıda normal, kişinin ilk 2 dakikasıdır.

    python yorgunluk/egit.py --olcum veri/rldd_olcum
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from oznitelik import ADLAR, KARAR_PENCERE, KOLONLAR, NORMAL_SN, Kirp, kalibre, pencereler

KOK = Path(__file__).resolve().parents[1]
CIKTI = KOK / "sonuclar" / "yorgunluk"
TOHUM = 42


def o(m):
    return make_pipeline(Kirp(), StandardScaler(), m)


def oylama() -> VotingClassifier:
    """Lojistik regresyon + Random Forest + SVM: üçünün olasılıklarının ortalaması."""
    return VotingClassifier([
        ("lr", o(LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))),
        ("rf", RandomForestClassifier(300, max_depth=5, min_samples_leaf=5, class_weight="balanced", random_state=TOHUM)),
        ("svm", CalibratedClassifierCV(o(SVC(C=1, gamma=0.01, class_weight="balanced")), cv=3)),
    ], voting="soft")  # fmt: skip


def bir_dakika(s: np.ndarray, d: pd.DataFrame) -> np.ndarray:
    """Her videoda son 3 pencerenin ortalaması; yalnızca geçmişe bakar, canlıda da aynısı yapılır."""
    video = [d.kisi.astype(str), d.durum]
    return pd.Series(s, index=d.index).groupby(video).transform(lambda x: x.rolling(KARAR_PENCERE, min_periods=1).mean()).values


MODELLER = {
    "Hiç öğrenmeyen": (DummyClassifier(), {}),
    "Naive Bayes": (o(GaussianNB()), {}),
    "Lojistik regresyon": (o(LogisticRegression(max_iter=2000, class_weight="balanced")), {"logisticregression__C": [0.01, 0.1, 1]}),
    "KNN": (o(KNeighborsClassifier()), {"kneighborsclassifier__n_neighbors": [15, 41, 81]}),
    "Karar ağacı": (DecisionTreeClassifier(class_weight="balanced", random_state=TOHUM), {"max_depth": [3, 5, 8]}),
    "Random Forest": (RandomForestClassifier(300, class_weight="balanced", random_state=TOHUM), {"max_depth": [5, 10, None], "min_samples_leaf": [5, 20]}),
    "SVM (RBF)": (o(SVC(class_weight="balanced", cache_size=500)), {"svc__C": [0.3, 1, 10], "svc__gamma": ["scale", 0.01]}),
    "Oylama (LR+RF+SVM)": (oylama(), {}),
}


def yukle(klasor: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(pencereler, kişi başına normal)."""
    parca, normal = [], {}
    for y in sorted(klasor.rglob("kat*_kisi*_durum*.csv.gz")):
        kat, kisi, durum = re.match(r"kat(\d+)_kisi(.+?)(?:p\d)?_durum(\d+)", y.name).groups()
        d = pd.read_csv(y)
        parca.append(pencereler(d).assign(kat=int(kat), kisi=kisi, durum=int(durum)))
        if durum == "5" and kisi not in normal and len(n := pencereler(d[d.t < NORMAL_SN])):
            normal[kisi] = n[ADLAR].mean()
    if not parca:
        raise SystemExit(f"Ölçüm dosyası yok: {klasor}")
    return pd.concat(parca, ignore_index=True), pd.DataFrame(normal).T


def skor(m, X) -> np.ndarray:
    return m.decision_function(X) if hasattr(m, "decision_function") else m.predict_proba(X)[:, 1]


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--olcum", type=Path, required=True)
    a = a.parse_args()
    CIKTI.mkdir(parents=True, exist_ok=True)
    t, normal = yukle(a.olcum)
    print("Pencere:", len(t), "| kişi:", t.kisi.nunique(), "| kat:", sorted(t.kat.unique()), flush=True)
    print(t.groupby("durum").size().to_dict())
    ikili = t[(t.durum != 5) & t.kisi.isin(normal.index)].reset_index(drop=True)
    X, y = kalibre(ikili, normal.loc[ikili.kisi]), (ikili.durum == 10).astype(int)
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
        satir.append({"Model": ad, "Kesinlik": precision_score(y, p, average="macro", zero_division=0), "Hassasiyet": recall_score(y, p, average="macro"), "Doğruluk": accuracy_score(y, p), "Katlar arası sapma": np.std(katlar), "F1 (macro)": f1_score(y, p, average="macro"), "ROC-AUC": roc_auc_score(y, s), "1 dk doğruluk": accuracy_score(y, bir_dakika(s, ikili) > (0.5 if s.min() >= 0 else 0)), "1 dk ROC-AUC": roc_auc_score(y, bir_dakika(s, ikili)), "Video doğruluğu": accuracy_score(v.durum, v.p > 0.5)})
        np.savetxt(CIKTI / f"hata_matrisi_{len(satir) - 1}.csv", confusion_matrix(y, p), fmt="%d", delimiter=",")
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in satir[-1].items()}, flush=True)
    sonuc = pd.DataFrame(satir).round(3)
    sonuc.to_csv(CIKTI / "modeller.csv", index=False)
    tahmin.to_csv(CIKTI / "tahminler.csv", index=False)

    # Canlı model: kişi bazlı ROC-AUC'si en yüksek olan, tüm kişilerle yeniden eğitilir. Raporlanan başarı yukarıdaki testten gelir.
    secilen = sonuc.loc[sonuc["ROC-AUC"].idxmax(), "Model"]

    def egit(ad: str):
        return GridSearchCV(*MODELLER[ad], scoring="f1_macro", cv=GroupKFold(5), n_jobs=-1).fit(X, y, groups=ikili.kisi).best_estimator_

    joblib.dump({"ad": secilen, "model": egit(secilen), "oznitelikler": KOLONLAR}, KOK / "modeller" / "yorgunluk.joblib")
    pd.DataFrame({"secilen": [secilen]}).to_csv(CIKTI / "secilen.csv", index=False)
    print("Seçilen:", secilen)
    pd.Series(egit("Random Forest").feature_importances_, KOLONLAR).sort_values(ascending=False).round(4).to_csv(CIKTI / "oznitelik_onemi.csv", header=["onem"])
    b = PCA(2).fit_transform(StandardScaler().fit_transform(X))
    ikili.assign(pc1=b[:, 0], pc2=b[:, 1])[["kisi", "durum", "pc1", "pc2"]].round(3).to_csv(CIKTI / "pca.csv", index=False)


if __name__ == "__main__":
    main()

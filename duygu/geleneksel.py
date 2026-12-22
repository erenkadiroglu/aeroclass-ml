"""HOG + PCA + geleneksel sınıflandırıcılar (4. ve 6. hafta).

Ayarlar eğitim kümesinde 3 katlı çapraz doğrulamayla, macro-F1'e göre seçilir. Test kümesi yalnızca sonda kullanılır.
Sınıf dengesizliği yapay örnekle değil sınıf ağırlığıyla ele alınır.
"""

from __future__ import annotations

import json

import cv2
import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from veri import KOK, TOHUM, liste

CIKTI = KOK / "sonuclar" / "duygu"


def hog_cikar(yol: str) -> np.ndarray:
    return hog_ozellik(cv2.imread(yol, cv2.IMREAD_GRAYSCALE))


def hog_ozellik(gri: np.ndarray) -> np.ndarray:
    g = cv2.resize(gri, (96, 96))
    return hog(g, orientations=9, pixels_per_cell=(12, 12), cells_per_block=(2, 2), block_norm="L2-Hys").astype(np.float32)


def olc(y, p) -> dict:
    o = {"average": "macro", "zero_division": 0}
    return {"Kesinlik": precision_score(y, p, **o), "Hassasiyet": recall_score(y, p, **o), "Doğruluk": accuracy_score(y, p), "F1 (macro)": f1_score(y, p, **o)}


def hat(m):
    return make_pipeline(StandardScaler(), PCA(200, random_state=TOHUM), m)


MODELLER = {
    "Hiç öğrenmeyen (en sık sınıf)": (DummyClassifier(), {}),
    "Lojistik regresyon": (hat(LogisticRegression(max_iter=1000, class_weight="balanced")), {"logisticregression__C": [0.001, 0.01, 0.1]}),
    "KNN": (hat(KNeighborsClassifier(weights="distance")), {"kneighborsclassifier__n_neighbors": [5, 11, 21]}),
    "Random Forest": (hat(RandomForestClassifier(300, class_weight="balanced_subsample", random_state=TOHUM)), {"randomforestclassifier__min_samples_leaf": [2, 8]}),
    "SVM (RBF)": (hat(SVC(class_weight="balanced", cache_size=600)), {"svc__C": [3, 10], "svc__gamma": ["scale", 0.0005]}),
}


def main() -> None:
    CIKTI.mkdir(parents=True, exist_ok=True)
    d = liste()
    X = np.stack(Parallel(n_jobs=-1)(delayed(hog_cikar)(y) for y in d.yol))
    e, t = (d.kume != "test").values, (d.kume == "test").values  # çapraz doğrulama kullanıldığı için doğrulama da eğitime girer
    print("HOG:", X.shape, flush=True)
    satir = []
    for ad, (m, izgara) in MODELLER.items():
        s = GridSearchCV(m, izgara, scoring="f1_macro", cv=3, n_jobs=4).fit(X[e], d.sinif[e])
        p = s.predict(X[t])
        satir.append({"Model": ad, "Çapraz doğrulama F1": s.best_score_, **olc(d.sinif[t], p), "Ayar": json.dumps(s.best_params_)})
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in satir[-1].items()}, flush=True)
        if ad.startswith("SVM"):
            joblib.dump(s.best_estimator_, KOK / "modeller" / "duygu_hog_svm.joblib")
            np.savetxt(CIKTI / "hata_matrisi_hog_svm.csv", confusion_matrix(d.sinif[t], p), fmt="%d", delimiter=",")
    pd.DataFrame(satir).round(3).to_csv(CIKTI / "geleneksel.csv", index=False)


if __name__ == "__main__":
    main()

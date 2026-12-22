"""Sensörlerden kişi sayısı: regresyon modellerinin karşılaştırılması.

Bölme gün bazlıdır: 44 günün 9'u en baştan ayrılır ve yalnızca en sonda, bir kez kullanılır.
Hiperparametreler kalan 35 günde GridSearchCV + GroupKFold ile seçilir.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from veri import KOK, OZNITELIKLER, tablo

CIKTI = KOK / "sonuclar" / "kisi_sayisi"
TOHUM = 42
MESAI = (6 * 60, 18 * 60)  # UTC; gece saatleri zaten boş olduğu için ayrıca raporlanır

MODELLER = {
    "Hiç öğrenmeyen (ortalama)": (DummyRegressor(), {}),
    "Hiç öğrenmeyen (medyan)": (DummyRegressor(strategy="median"), {}),
    "Doğrusal regresyon": (make_pipeline(StandardScaler(), LinearRegression()), {}),
    "Polinom (2. derece)": (make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(), Ridge()), {"ridge__alpha": [1, 100, 1000]}),
    "Ridge": (make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": [0.1, 10, 100, 1000]}),
    "Lasso": (make_pipeline(StandardScaler(), Lasso(max_iter=5000)), {"lasso__alpha": [0.001, 0.01, 0.1, 0.5]}),
    "Karar ağacı": (DecisionTreeRegressor(random_state=TOHUM), {"max_depth": [4, 6, 8, 12], "min_samples_leaf": [10, 50]}),
    "Random Forest": (RandomForestRegressor(200, random_state=TOHUM), {"max_depth": [8, 14, None], "min_samples_leaf": [3, 15], "max_features": [0.4]}),
    "SVR": (make_pipeline(StandardScaler(), SVR(cache_size=800)), {"svr__C": [10, 50], "svr__gamma": ["scale", 0.03]}),
}


def olc(y, p) -> dict:
    p = np.clip(p, 0, None)
    return {"MAE": mean_absolute_error(y, p), "RMSE": mean_squared_error(y, p) ** 0.5, "R2": r2_score(y, p)}


def bol(t: pd.DataFrame):
    i, j = next(GroupShuffleSplit(1, test_size=0.2, random_state=TOHUM).split(t, groups=t.gun))
    return t.iloc[i], t.iloc[j]


def ara(ad: str, egitim: pd.DataFrame, sutunlar: list[str]) -> GridSearchCV:
    model, izgara = MODELLER[ad]
    s = GridSearchCV(model, izgara, scoring="neg_mean_absolute_error", cv=GroupKFold(5), n_jobs=-1)
    return s.fit(egitim[sutunlar], egitim.kisi, groups=egitim.gun)


def karsilastir() -> None:
    egitim, test = bol(tablo())
    mesai = test.dk.between(*MESAI)
    satirlar, en_iyi = [], None
    for ad in MODELLER:
        s = ara(ad, egitim, OZNITELIKLER)
        p = s.predict(test[OZNITELIKLER])
        satirlar.append({"Model": ad, "Doğrulama MAE": -s.best_score_, "Eğitim MAE": olc(egitim.kisi, s.predict(egitim[OZNITELIKLER]))["MAE"], **{f"Test {k}": v for k, v in olc(test.kisi, p).items()}, "Test MAE (mesai)": olc(test.kisi[mesai], p[mesai])["MAE"], "Ayar": json.dumps(s.best_params_)})
        print(pd.DataFrame(satirlar[-1:]).round(3).to_string(index=False, header=len(satirlar) == 1), flush=True)
        if ad.startswith("Hiç"):
            continue
        if en_iyi is None or -s.best_score_ < en_iyi[1]:  # seçim testle değil doğrulamayla
            en_iyi = (ad, -s.best_score_, s.best_estimator_, p)
    pd.DataFrame(satirlar).round(3).to_csv(CIKTI / "modeller.csv", index=False)
    test.assign(tahmin=np.clip(en_iyi[3], 0, None))[["oda", "gun", "dk", "kisi", "tahmin"]].to_csv(CIKTI / "test_tahminleri.csv", index=False)
    joblib.dump({"model": en_iyi[2], "ad": en_iyi[0], "oznitelikler": OZNITELIKLER}, KOK / "modeller" / "kisi_sayisi.joblib")
    print("Seçilen:", en_iyi[0])


if __name__ == "__main__":
    CIKTI.mkdir(parents=True, exist_ok=True)
    karsilastir()

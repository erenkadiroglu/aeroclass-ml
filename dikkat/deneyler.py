"""Dikkat bölümünün yan deneyleri. Test kümesine bakılmaz; yalnızca eğitim ve doğrulama kişileri kullanılır.

1. Kamera açısı: başın/bakışın mutlak açısı eklenince ne kazanılıyor?
2. Bölme tuzağı: klipler rastgele bölünürse sonuç ne kadar iyi görünüyor?
3. Diğer etiketler: sıkılma, kafa karışıklığı, hayal kırıklığı da tahmin edilebilir mi?

    python dikkat/deneyler.py --veri veri/daisee
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict

from egit import CIKTI, TOHUM, o, yukle
from oznitelik import ADLAR


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--veri", type=Path, required=True)
    a = a.parse_args()
    d, z = yukle(a.veri), np.load(a.veri / "olcum.npz")
    d = d[d.kume != "test"].reset_index(drop=True)
    aci = pd.DataFrame([[f(z[k][:, i]) for i in range(3) for f in (np.nanmean, lambda x: np.nanpercentile(x, 10), lambda x: np.nanpercentile(x, 90))] for k in d.klip])
    m, kisi = o(LogisticRegression(C=0.001, class_weight="balanced", max_iter=3000)), GroupKFold(5)

    def auc(X, y, cv, g=None) -> float:
        return roc_auc_score(y, cross_val_predict(m, X, y, groups=g, cv=cv, method="decision_function", n_jobs=-1))

    X, satir = d[ADLAR].values, []
    satir.append(("Kullanılan öznitelikler, kişi bazlı", auc(X, d.dusuk, kisi, d.kisi)))
    satir.append(("+ başın mutlak açısı, kişi bazlı", auc(np.hstack([X, aci]), d.dusuk, kisi, d.kisi)))
    satir.append(("Rastgele bölme (yanlış yöntem)", auc(X, d.dusuk, StratifiedKFold(5, shuffle=True, random_state=TOHUM))))
    for ad, s in (("Sıkılma", "Boredom"), ("Kafa karışıklığı", "Confusion"), ("Hayal kırıklığı", "Frustration")):
        satir.append((f"{ad} yüksek (>=2), kişi bazlı", auc(X, (d[s] >= 2).astype(int), kisi, d.kisi)))
    s = pd.DataFrame(satir, columns=["Deney", "ROC-AUC"]).round(3)
    print(s.to_string(index=False))
    s.to_csv(CIKTI / "deneyler.csv", index=False)


if __name__ == "__main__":
    main()

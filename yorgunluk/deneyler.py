"""İki ek deney (Random Forest): üç sınıf ve bölme yönteminin etkisi.

    python yorgunluk/deneyler.py --olcum veri/rldd_olcum
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import PredefinedSplit, StratifiedKFold, cross_val_predict

from egit import CIKTI, TOHUM, yukle
from oznitelik import SECILI, kalibre


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--olcum", type=Path, required=True)
    t, normal = yukle(a.parse_args().olcum)
    t = t[t.kisi.isin(normal.index)].reset_index(drop=True)
    ikili = t[t.durum != 5]
    # Ayar aranmaz; iki bölme de aynı modelle karşılaştırılır.
    rf = RandomForestClassifier(300, max_depth=10, min_samples_leaf=5, class_weight="balanced", random_state=TOHUM, n_jobs=-1)
    satir = []
    for ad, d, bol in [
        ("Uyanık / uykulu, kişi bazlı", ikili, PredefinedSplit(ikili.kat)),
        ("Uyanık / uykulu, rastgele pencere (hatalı yöntem)", ikili, StratifiedKFold(4, shuffle=True, random_state=TOHUM)),
        ("Üç sınıf, kişi bazlı", t, PredefinedSplit(t.kat)),
    ]:
        # Kişinin normali "az dikkatli" kaydından geldiği için üç sınıflı deneyde kullanılmaz; cevabı ele verirdi.
        X = d[SECILI] if d is t else kalibre(d, normal.loc[d.kisi])
        p = cross_val_predict(rf, X, d.durum, cv=bol)
        satir.append({"Deney": ad, "Pencere": len(d), "Şans düzeyi": 1 / d.durum.nunique(), "Doğruluk": accuracy_score(d.durum, p), "F1 (macro)": f1_score(d.durum, p, average="macro")})
        if d is t:
            np.savetxt(CIKTI / "hata_matrisi_uc_sinif.csv", confusion_matrix(d.durum, p), fmt="%d", delimiter=",")
            print(confusion_matrix(d.durum, p))
    s = pd.DataFrame(satir).round(3)
    s.to_csv(CIKTI / "deneyler.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()

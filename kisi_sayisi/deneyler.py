"""Ek deneyler: hangi sensör ne kadar katkı veriyor, yeni bir odada ne oluyor, rastgele bölme neden yanıltıyor?

Model sabittir (Random Forest). Sensör deneyleri yalnızca eğitim günlerindeki çapraz doğrulamayla ölçülür.
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict, train_test_split

from egit import CIKTI, TOHUM, bol, olc
from veri import HAVALANDIRMA, ISIK, ODALAR, OZNITELIKLER, TEMEL, tablo


def rf() -> RandomForestRegressor:
    return RandomForestRegressor(200, max_depth=14, min_samples_leaf=15, max_features=0.4, n_jobs=-1, random_state=TOHUM)


def main() -> None:
    t = tablo()
    egitim, test = bol(t)
    s = []

    def ekle(grup, ad, y, p):
        s.append({"Deney": grup, "Durum": ad, **olc(y, p), "Medyan kıyası MAE": (y - y.median()).abs().mean()})

    for ad, sutun in {
        "Tüm sensörler": OZNITELIKLER,
        "Işık yok": TEMEL + HAVALANDIRMA,
        "Havalandırma yok": TEMEL + ISIK,
        "Yalnızca CO2, sıcaklık, nem": TEMEL,
    }.items():
        ekle("Sensör katkısı", ad, egitim.kisi, cross_val_predict(rf(), egitim[sutun], egitim.kisi, groups=egitim.gun, cv=GroupKFold(5)))
    for o, (ad, _) in ODALAR.items():
        a, b = egitim[egitim.oda != o], test[test.oda == o]
        ekle("Hiç görülmemiş oda", ad, b.kisi, rf().fit(a[OZNITELIKLER], a.kisi).predict(b[OZNITELIKLER]))
        ekle("Aynı oda, yeni gün", ad, b.kisi, rf().fit(egitim[OZNITELIKLER], egitim.kisi).predict(b[OZNITELIKLER]))
    a, b = train_test_split(t, test_size=0.2, random_state=TOHUM)
    ekle("Bölme", "Rastgele (yanıltıcı)", b.kisi, rf().fit(a[OZNITELIKLER], a.kisi).predict(b[OZNITELIKLER]))
    ekle("Bölme", "Gün bazlı", test.kisi, rf().fit(egitim[OZNITELIKLER], egitim.kisi).predict(test[OZNITELIKLER]))
    s = pd.DataFrame(s).round(2)
    s.to_csv(CIKTI / "deneyler.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()

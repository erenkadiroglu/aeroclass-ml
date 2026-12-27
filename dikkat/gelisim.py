"""Dikkat modeli için üç geliştirme denemesi. Seçim doğrulama kişilerinde yapılır; teste yalnızca seçilen yapılandırmayla bakılır.

1. Kişinin kendi normali: yorgunlukta olduğu gibi, kişinin ilk 1 dakikası (ilk 6 klibi) onun normalidir; model ölçümün kendisini
   ve normalden farkını görür. Etiket gerekmez, canlıda da aynısı yapılır. Bu 6 klip hiçbir yapılandırmada puanlanmaz, bütün
   satırlar aynı kliplerde karşılaştırılır.
2. Son 30 saniye: karar, aynı oturumdaki son 3 klibin (yalnızca geçmiş) ortalamasıyla verilir.
3. Gradyan artırma (HistGradientBoosting): ağaçları sırayla, öncekinin hatasını düzelterek kurar.

    python dikkat/gelisim.py --veri veri/daisee
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold

from egit import CIKTI, MODELLER, TOHUM, esik_sec, skor, yukle
from oznitelik import ADLAR

NORMAL_KLIP, SON = 6, 3


def hazirla(d: pd.DataFrame) -> pd.DataFrame:
    d = d.sort_values("klip").reset_index(drop=True)
    d["oturum"], d["sira"] = d.klip.str[:7], d.groupby("kisi").cumcount()
    normal = d[d.sira < NORMAL_KLIP].groupby("kisi")[ADLAR].mean()
    fark = (d[ADLAR] - normal.reindex(d.kisi).values).add_suffix("_fark")
    return pd.concat([d, fark], axis=1)


def son30(s: np.ndarray, d: pd.DataFrame) -> np.ndarray:
    return pd.Series(s, index=d.index).groupby(d.oturum.values).transform(lambda x: x.rolling(SON, min_periods=1).mean()).values


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--veri", type=Path, required=True)
    a = a.parse_args()
    d = hazirla(yukle(a.veri))
    farkli = [f"{x}_fark" for x in ADLAR]
    e = d[d.kume == "egitim"].dropna(subset=farkli)
    v, t = (d[(d.kume == k) & (d.sira >= NORMAL_KLIP)].dropna(subset=farkli) for k in ("dogrulama", "test"))
    hgb = (HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False, random_state=TOHUM),
           {"learning_rate": [0.03], "max_iter": [200, 400], "max_depth": [3], "min_samples_leaf": [40, 100], "l2_regularization": [1.0]})  # fmt: skip
    modeller = {"Oylama (LR+RF)": MODELLER["Oylama (LR+RF)"], "Lojistik regresyon": MODELLER["Lojistik regresyon"], "Gradyan artırma": hgb}
    satir, skorlar = [], {}
    for mad, (m, izgara) in modeller.items():
        for oad, sutun in (("ölçümler", ADLAR), ("ölçümler + kişinin normalinden fark", [*ADLAR, *farkli])):
            g = GridSearchCV(m, izgara, scoring="roc_auc", cv=GroupKFold(5), n_jobs=-1).fit(e[sutun], e.dusuk, groups=e.kisi).best_estimator_
            sv, st = skor(g, v[sutun]), skor(g, t[sutun])
            for kad, f in (("10 sn", lambda s, x: s), ("son 30 sn", son30)):
                ad = f"{mad} | {oad} | {kad}"
                skorlar[ad] = (f(sv, v), f(st, t))
                satir.append({"Model": mad, "Öznitelik": oad, "Karar": kad, "Doğrulama AUC": roc_auc_score(v.dusuk, skorlar[ad][0])})
                print(satir[-1], flush=True)
    s = pd.DataFrame(satir)
    en = s.loc[s["Doğrulama AUC"].idxmax()]
    temel = s[(s.Model == "Oylama (LR+RF)") & (s["Öznitelik"] == "ölçümler") & (s.Karar == "10 sn")].iloc[0]
    sonuc = []
    for ad, r in (("Mevcut", temel), ("Doğrulamada en iyi", en)):
        k = f"{r.Model} | {r['Öznitelik']} | {r.Karar}"
        sv, st = skorlar[k]
        esik = esik_sec(v.dusuk, sv)
        sonuc.append({"Yapılandırma": ad, "Model": r.Model, "Öznitelik": r["Öznitelik"], "Karar": r.Karar, "Doğrulama AUC": r["Doğrulama AUC"],
                      "Test ROC-AUC": roc_auc_score(t.dusuk, st), "Test dengeli doğruluk": balanced_accuracy_score(t.dusuk, st > esik)})  # fmt: skip
    rr, kisi, fark = np.random.default_rng(TOHUM), t.kisi.unique(), []
    yer = {k: np.flatnonzero(t.kisi.values == k) for k in kisi}
    a0, a1 = skorlar[f"{temel.Model} | {temel['Öznitelik']} | {temel.Karar}"][1], skorlar[f"{en.Model} | {en['Öznitelik']} | {en.Karar}"][1]
    y = t.dusuk.values
    for _ in range(2000):
        i = np.concatenate([yer[k] for k in rr.choice(kisi, len(kisi))])
        if 0 < y[i].sum() < len(i):
            fark.append(roc_auc_score(y[i], a1[i]) - roc_auc_score(y[i], a0[i]))
    sonuc = pd.DataFrame(sonuc).round(3)
    sonuc["Test AUC farkı %95"] = ["", f"{np.percentile(fark, 2.5):+.3f} / {np.percentile(fark, 97.5):+.3f}"]
    s.round(3).to_csv(CIKTI / "gelisim_dogrulama.csv", index=False)
    sonuc.to_csv(CIKTI / "gelisim.csv", index=False)
    print(f"\n{len(v)} doğrulama, {len(t)} test klibi (kişilerin ilk {NORMAL_KLIP} klibi normal için ayrıldı)")
    print(s.round(3).sort_values("Doğrulama AUC", ascending=False).to_string(index=False), "\n\n", sonuc.to_string(index=False))


if __name__ == "__main__":
    main()

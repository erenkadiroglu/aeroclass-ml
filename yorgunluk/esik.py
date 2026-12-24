"""Yorgunluk modeli yeni bir ortamda da çalışıyor mu, canlıda "uykulu" yazısının eşiği ne olmalı?

    python yorgunluk/esik.py --olcum veri/rldd_olcum

DAiSEE'de ders videosunu ilgiyle izleyen kişiler, modelin hiç görmediği ortamdır. Uyku etiketi yoktur; ilgili oldukları için
"uykulu" denmesi büyük olasılıkla yanlış alarmdır. Kişi başına 6 klip (1 dakika) indirilir, ölçülür, silinir.

1. Ortam kayması (doğrulama + test kümesinden kişiler): bir ölçüm, iki veri setinin uyanık kişilerini kolayca ayırıyorsa uykuyu
   değil ortamı anlatıyordur. AUC'si 0,65'i aşan ölçümler çıkarılır (oznitelik.SECILI).
2. Onay ve eşik (eğitim kümesinden başka kişiler): 17 ölçümle 11 ölçüm karşılaştırılır, 2 dakikalık kararın eşikleri çıkarılır.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from egit import CIKTI, KOK, iki_dakika, yukle
from oznitelik import ADLAR, SECILI, pencere_oznitelik
from yuz import SUTUNLAR, YuzOlcer, model_yolu


def daisee_kisi(klipler: list[dict]) -> list[float] | None:
    import uzaktan

    uzaktan.ADRES = "https://www.kaggle.com/api/v1/datasets/download/olgaparfenova/daisee"
    cv2.setNumThreads(1)
    olcer, satir, t0 = YuzOlcer(model_yolu(KOK / "modeller")), [], 0.0
    for v in klipler:
        with tempfile.TemporaryDirectory(prefix="daisee_") as g:
            yol = Path(g) / "klip.avi"
            uzaktan.indir(v, yol)
            k, i = cv2.VideoCapture(str(yol)), 0
            fps = k.get(cv2.CAP_PROP_FPS) or 30
            while k.grab():
                if i % 2 == 0:  # 15 kare/sn
                    satir.append(olcer.olc(k.retrieve()[1], t0 + i / fps)[0])
                i += 1
            t0 += i / fps
    olcer.kapat()
    d = pd.DataFrame(satir, columns=SUTUNLAR)
    return pencere_oznitelik(d[d.t < 60])


def daisee_klipleri(egitim: bool) -> list[list[dict]]:
    import importlib.util

    sys.modules.pop("oznitelik", None)  # dikkat/ klasöründeki aynı adlı dosya yüklensin
    sys.path.insert(0, str(KOK / "dikkat"))
    s = importlib.util.spec_from_file_location("dikkat_olcum", KOK / "dikkat" / "olcum.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    d = m.liste()
    sys.path.remove(str(KOK / "dikkat"))
    sys.modules.pop("oznitelik", None)
    d = d[((d.kume == "egitim") == egitim) & (d.Engagement >= 2)].sort_values("klip")
    return [g.iloc[len(g) // 2 :].head(6).to_dict("records") for _, g in d.groupby("kisi") if len(g) >= 12]


def daisee(ad: str, egitim: bool) -> pd.DataFrame:
    yol = KOK / "veri" / "daisee" / f"dakika_{ad}.csv"
    if not yol.exists():
        with ProcessPoolExecutor(4) as h:
            o = [x for x in h.map(daisee_kisi, daisee_klipleri(egitim)) if x is not None]
        pd.DataFrame(o, columns=ADLAR).to_csv(yol, index=False)
    return pd.read_csv(yol)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--olcum", type=Path, required=True)
    a = a.parse_args()
    t = yukle(a.olcum)
    t = t[t.durum != 5].reset_index(drop=True)
    y, model = (t.durum == 10).values, joblib.load(KOK / "modeller" / "yorgunluk.joblib")["model"]

    ilk, uyanik = daisee("secim", False), t[~y]
    kayma = {o: roc_auc_score(np.r_[np.zeros(len(uyanik)), np.ones(len(ilk))], np.r_[uyanik[o], ilk[o]]) for o in ADLAR}
    k = pd.DataFrame({"Uykuyu ayırma (AUC)": {o: roc_auc_score(y, t[o]) for o in ADLAR}, "Ortamı ayırma (AUC)": kayma})
    k = k.where(k >= 0.5, 1 - k).round(3).rename_axis("Ölçüm")
    assert [o for o in ADLAR if k["Ortamı ayırma (AUC)"][o] <= 0.65] == SECILI, "SECILI listesi bu tabloyla uyuşmuyor"
    k.to_csv(CIKTI / "ortam_kaymasi.csv")

    yeni, satir = daisee("onay", True), []
    for ad, sutun in (("17 ölçüm", ADLAR), ("11 ölçüm", SECILI)):
        p = np.zeros(len(t))
        for kat in t.kat.unique():
            e = (t.kat != kat).values
            p[~e] = clone(model).fit(t[sutun][e], y[e]).predict_proba(t[sutun][~e])[:, 1]
        p, q = iki_dakika(p, t), clone(model).fit(t[sutun], y).predict_proba(yeni[sutun])[:, 1]
        satir += [{"Model": ad, "Eşik": e, "Yakalanan uykulu (RLDD)": (p[y] > e).mean(), "Yanlış alarm (RLDD uyanık)": (p[~y] > e).mean(), "Uykulu denen ilgili kişi (DAiSEE)": (q > e).mean()} for e in (0.5, 0.6, 0.65, 0.7, 0.75, 0.8)]
    s = pd.DataFrame(satir).round(3)
    print(k.to_string(), "\n\n", len(yeni), "yeni DAiSEE kişisi\n", s.to_string(index=False))
    s.to_csv(CIKTI / "canli_esik.csv", index=False)


if __name__ == "__main__":
    main()

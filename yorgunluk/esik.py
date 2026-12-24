"""Yorgunluk modeli yeni bir ortamda da çalışıyor mu, canlıda "uykulu" yazısının eşiği ne olmalı?

    python yorgunluk/esik.py --olcum veri/rldd_olcum

DAiSEE'de ders videosunu ilgiyle izleyen kişiler, modelin hiç görmediği ortamdır. Uyku etiketi yoktur; ilgili oldukları için
"uykulu" denmesi büyük olasılıkla yanlış alarmdır. Kişi başına art arda 12 klip (2 dakika) indirilir, ölçülür, silinir:
ilk dakika kişinin normalidir, karar ikinci dakikada verilir (canlıdaki en kötü durum: normal yalnızca 1 dakikadan öğrenilmiş).

1. Ortam kayması (doğrulama + test kümesinden kişiler): bir ölçüm, iki veri setinin uyanık kişilerini kolayca ayırıyorsa uykuyu
   değil ortamı anlatıyordur; oznitelik.SECILI bu tabloya göre seçildi.
2. Eşik (yukarıdakiler ve eğitim kümesinden başka kişiler): herkese ortak normal ile kişisel normal karşılaştırılır.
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

from egit import CIKTI, KOK, bir_dakika, yukle
from oznitelik import ADLAR, KOLONLAR, SECILI, kalibre, pencereler
from yuz import SUTUNLAR, YuzOlcer, model_yolu


def daisee_kisi(klipler: list[dict]) -> pd.DataFrame:
    """Bir kişinin art arda 12 klibi (2 dakika), saniyede 15 ölçüm. Video silinir."""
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
                if i % 2 == 0:
                    satir.append(olcer.olc(k.retrieve()[1], t0 + i / fps)[0])
                i += 1
            t0 += i / fps
    olcer.kapat()
    return pd.DataFrame(satir, columns=SUTUNLAR).assign(kisi=klipler[0]["kisi"])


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
    return [g.iloc[len(g) // 2 :].head(12).to_dict("records") for _, g in d.groupby("kisi") if len(g) >= 24]


def daisee(ad: str, egitim: bool) -> pd.DataFrame:
    yol = KOK / "veri" / "daisee" / f"iki_dakika_{ad}.csv.gz"
    if not yol.exists():
        with ProcessPoolExecutor(4) as h:
            pd.concat(h.map(daisee_kisi, daisee_klipleri(egitim))).round(5).to_csv(yol, index=False)
    return pd.read_csv(yol, dtype={"kisi": str})


def daisee_pencereler(ad: str, egitim: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(ikinci dakikanın pencereleri, aynı sırada kişinin normali)."""
    parca, normal = [], []
    for kisi, g in daisee(ad, egitim).groupby("kisi"):
        n, p = pencereler(g[g.t < 60]), pencereler(g[(g.t >= 60) & (g.t < 120)].assign(t=lambda x: x.t - 60))
        if len(n) and len(p):
            parca.append(p.assign(kisi=kisi, durum=0))
            normal.append(pd.DataFrame([n[ADLAR].mean()] * len(p)))
    return pd.concat(parca, ignore_index=True), pd.concat(normal, ignore_index=True)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--olcum", type=Path, required=True)
    a = a.parse_args()
    t, normal = yukle(a.olcum)
    t = t[(t.durum != 5) & t.kisi.isin(normal.index)].reset_index(drop=True)
    y, model = (t.durum == 10).values, joblib.load(KOK / "modeller" / "yorgunluk.joblib")["model"]

    (ilk, ilk_normal), uyanik = daisee_pencereler("secim", False), t[~y]
    kayma = {o: roc_auc_score(np.r_[np.zeros(len(uyanik)), np.ones(len(ilk))], np.r_[uyanik[o], ilk[o]]) for o in ADLAR}
    k = pd.DataFrame({"Uykuyu ayırma (AUC)": {o: roc_auc_score(y, t[o]) for o in ADLAR}, "Ortamı ayırma (AUC)": kayma})
    k = k.where(k >= 0.5, 1 - k).round(3).assign(Kullanılan=[o in SECILI for o in ADLAR]).rename_axis("Ölçüm")
    k.to_csv(CIKTI / "ortam_kaymasi.csv")

    (onay, onay_normal), satir = daisee_pencereler("onay", True), []
    yeni, yeni_normal = pd.concat([ilk, onay], ignore_index=True), pd.concat([ilk_normal, onay_normal], ignore_index=True)
    kisisel, yeni_kisisel = kalibre(t, normal.loc[t.kisi]), kalibre(yeni, yeni_normal)
    for ad, sutun in (("Herkese ortak normal", SECILI), ("Kişinin kendi normali", KOLONLAR)):
        p = np.zeros(len(t))
        for kat in t.kat.unique():
            e = (t.kat != kat).values
            p[~e] = clone(model).fit(kisisel[sutun][e], y[e]).predict_proba(kisisel[sutun][~e])[:, 1]
        p, q = bir_dakika(p, t), clone(model).fit(kisisel[sutun], y).predict_proba(yeni_kisisel[sutun])[:, 1]
        q = pd.Series(q).groupby(yeni.kisi.values).mean()
        satir += [{"Model": ad, "Eşik": e, "Yakalanan uykulu (RLDD)": (p[y] > e).mean(), "Yanlış alarm (RLDD uyanık)": (p[~y] > e).mean(), "Uykulu denen ilgili kişi (DAiSEE)": (q > e).mean()} for e in (0.5, 0.55, 0.6, 0.65, 0.7, 0.8)]
    s = pd.DataFrame(satir).round(3)
    print(k.to_string(), "\n\n", yeni.kisi.nunique(), "DAiSEE kişisi\n", s.to_string(index=False))
    s.to_csv(CIKTI / "canli_esik.csv", index=False)


if __name__ == "__main__":
    main()

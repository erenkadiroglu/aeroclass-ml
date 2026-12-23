"""Canlıda "uykulu" yazısının eşiği: hangi eşikte kaç uykulu yakalanıyor, kaç uyanık kişiye yanlışlıkla uykulu deniyor?

    python yorgunluk/esik.py --olcum veri/rldd_olcum

1. UTA-RLDD, kişi bazlı: test edilen kişi eğitimde yok.
2. DAiSEE (modelin hiç görmediği ortam): ders videosunu ilgiyle izleyen kişiler. Uyku etiketi yoktur; ilgili oldukları için
   "uykulu" denmesi büyük olasılıkla yanlış alarmdır. Kişi başına 6 klip (1 dakika) indirilir, ölçülür, silinir.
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

from egit import CIKTI, KOK, yukle
from oznitelik import ADLAR, pencere_oznitelik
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


def daisee_klipleri() -> list[list[dict]]:
    import importlib.util

    sys.modules.pop("oznitelik", None)  # dikkat/ klasöründeki aynı adlı dosya yüklensin
    sys.path.insert(0, str(KOK / "dikkat"))
    s = importlib.util.spec_from_file_location("dikkat_olcum", KOK / "dikkat" / "olcum.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    d = m.liste()
    sys.path.remove(str(KOK / "dikkat"))
    sys.modules.pop("oznitelik", None)
    d = d[(d.kume != "egitim") & (d.Engagement >= 2)].sort_values("klip")
    return [g.iloc[len(g) // 2 :].head(6).to_dict("records") for _, g in d.groupby("kisi") if len(g) >= 12]


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--olcum", type=Path, required=True)
    a = a.parse_args()
    t = yukle(a.olcum)
    t = t[t.durum != 5].reset_index(drop=True)
    y, model = (t.durum == 10).values, joblib.load(KOK / "modeller" / "yorgunluk_rf.joblib")["model"]
    p = np.zeros(len(t))
    for k in t.kat.unique():
        e = (t.kat != k).values
        p[~e] = clone(model).fit(t[ADLAR][e], y[e]).predict_proba(t[ADLAR][~e])[:, 1]
    with ProcessPoolExecutor(4) as h:
        o = [x for x in h.map(daisee_kisi, daisee_klipleri()) if x is not None]
    q = model.predict_proba(pd.DataFrame(o, columns=ADLAR))[:, 1]
    s = pd.DataFrame([{"Eşik": e, "Yakalanan uykulu (RLDD)": (p[y] > e).mean(), "Yanlış alarm (RLDD uyanık)": (p[~y] > e).mean(), "Uykulu denen ilgili kişi (DAiSEE)": (q > e).mean()} for e in (0.5, 0.6, 0.7, 0.8)]).round(3)
    print(len(o), "DAiSEE kişisi\n", s.to_string(index=False))
    s.to_csv(CIKTI / "canli_esik.csv", index=False)


if __name__ == "__main__":
    main()

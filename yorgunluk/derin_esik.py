"""Yüz vektörlü yorgunluk modeli (yorgunluk/derin_degerlendir.py) yeni bir ortamda da çalışıyor mu, "uykulu" eşiği ne olmalı?

esik.py'nin yüz vektörlü hâlidir. DAiSEE'de ders videosunu ilgiyle izleyen 98 kişinin esik.py'deki aynı 12 klibi (2 dakika) yeniden
indirilir; saniyede bir hizalı yüzün vektörü hesaplanır, klip silinir (veri/daisee/derin_<ad>.npz, görüntü saklanmaz). İlk dakika
kişinin normalidir, karar ikinci dakikada verilir. Uyku etiketi yoktur; "uykulu" denmesi büyük olasılıkla yanlış alarmdır.

Eşik kuralı (sonuçlara bakılmadan yazıldı): DAiSEE'de "uykulu" denen kişi oranı ve RLDD uyanık pencerelerindeki yanlış alarm,
canlıdaki eski modelin aynı hesapla bulunan 0,65 eşiğindeki değerlerini aşmayan en düşük eşik. Yeni model bu eşikte eski modelden daha çok
uykulu yakalamıyorsa canlıya alınmaz.

Canlı vektör modeli (ölçekleme + PCA + lojistik regresyon) bütün RLDD kişileriyle eğitilip modeller/yorgunluk_vektor.joblib'e yazılır.

    python yorgunluk/derin_esik.py --olcum veri/rldd_olcum --derin veri/rldd_derin --model modeller/duygu_clip_vit_kdef.onnx
"""

from __future__ import annotations

import argparse
import tempfile
from multiprocessing import Pool
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from derin_degerlendir import vektorler
from derin_oznitelik import vektor_hesapla, vektor_oturumu, yuzler
from egit import CIKTI, KOK, bir_dakika, yukle
from esik import daisee_klipleri, daisee_pencereler
from oznitelik import KOLONLAR, PENCERE_SN, kalibre

ESKI_ESIK = 0.65
ESIKLER = np.round(np.arange(0.5, 0.851, 0.05), 2)


def siniflandirici():
    return make_pipeline(StandardScaler(), PCA(32, random_state=0), LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced"))


def daisee_yuzleri(klipler: list[dict]) -> tuple[str, np.ndarray, np.ndarray]:
    """(kişi, saniyeler, 100x100 hizalı yüzler): 12 klip art arda, saniyede bir. Klip silinir."""
    import uzaktan

    uzaktan.ADRES = "https://www.kaggle.com/api/v1/datasets/download/olgaparfenova/daisee"
    t, yuz, t0 = [], [], 0.0
    for v in klipler:
        with tempfile.TemporaryDirectory(prefix="daisee_") as g:
            yol = Path(g) / "klip.avi"
            uzaktan.indir(v, yol)
            k = cv2.VideoCapture(str(yol))
            fps = k.get(cv2.CAP_PROP_FPS) or 30
            sure = k.get(cv2.CAP_PROP_FRAME_COUNT) / fps or 10.0
            k.release()
            _, kt, ky = yuzler({"yol": str(yol)})
            t.append(kt + t0)
            yuz.append(ky)
            t0 += sure
    return klipler[0]["kisi"], np.concatenate(t), np.concatenate(yuz)


def daisee_vektor(ad: str, egitim: bool, model: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    yol = KOK / "veri" / "daisee" / f"derin_{ad}.npz"
    if not yol.exists():
        oturum, ayar = vektor_oturumu(model, Path(tempfile.gettempdir()) / "vektor_daisee.onnx")
        kisi, zt, zv, isler = [], [], [], daisee_klipleri(egitim)
        with Pool(3) as h:
            for n, (k, t, yuz) in enumerate(h.imap_unordered(daisee_yuzleri, isler), 1):
                kisi += [k] * len(t)
                zt.append(t)
                zv.append(vektor_hesapla(oturum, ayar, yuz)[0])
                print(f"[{n}/{len(isler)}] {ad} {k}: {len(t)} yüz", flush=True)
        np.savez_compressed(yol, kisi=np.array(kisi), t=np.concatenate(zt), vektor=np.concatenate(zv))
    z = np.load(yol)
    return {k: (z["t"][z["kisi"] == k], z["vektor"][z["kisi"] == k].astype(np.float32)) for k in np.unique(z["kisi"])}


def daisee_tablo(ad: str, egitim: bool, model: Path) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """(ikinci dakikanın pencereleri, aynı sırada normal ölçümler, aynı sırada [pencere vektörü, normalden farkı])."""
    p, normal = daisee_pencereler(ad, egitim)
    vek, x, eksik = daisee_vektor(ad, egitim, model), [], set()
    for kisi, bas in zip(p.kisi, p.bas, strict=True):
        zt, zv = vek.get(kisi, (np.zeros(0), np.zeros((0, 768))))
        if not (zt < 60).any() or not (zt >= 60).any():
            eksik.add(kisi)
            x.append(np.full(2 * 768, np.nan))
            continue
        m = (zt >= 60 + bas) & (zt < 60 + bas + PENCERE_SN)
        m = m if m.any() else zt >= 60
        pv, nv = zv[m].mean(0), zv[zt < 60].mean(0)
        x.append(np.r_[pv, pv - nv])
    x = np.array(x)
    tamam = ~np.isnan(x).any(1)
    print(f"DAiSEE {ad}: {p.kisi.nunique()} kişi, yüz vektörü olmayan {len(eksik)}", flush=True)
    return p[tamam].reset_index(drop=True), normal[tamam].reset_index(drop=True), x[tamam]


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--olcum", type=Path, required=True)
    a.add_argument("--derin", type=Path, required=True)
    a.add_argument("--model", type=Path, default=KOK / "modeller" / "duygu_clip_vit_kdef.onnx")
    a = a.parse_args()
    t0, normal = yukle(a.olcum)
    pv, nv, _, _ = vektorler(a.olcum, a.derin, t0)
    sec = ((t0.durum != 5) & t0.kisi.isin(normal.index)).values
    t, X_vek = t0[sec].reset_index(drop=True), np.hstack([pv, pv - nv])[sec]
    y, oylama = (t.durum == 10).values, joblib.load(KOK / "modeller" / "yorgunluk.joblib")["model"]
    X = kalibre(t, normal.loc[t.kisi])[KOLONLAR]

    yeni, yeni_x, yeni_vek = [], [], []
    for ad, egitim in (("secim", False), ("onay", True)):
        p, n, v = daisee_tablo(ad, egitim, a.model)
        yeni.append(p)
        yeni_x.append(kalibre(p, n)[KOLONLAR])
        yeni_vek.append(v)
    yeni, yeni_x, yeni_vek = pd.concat(yeni, ignore_index=True), pd.concat(yeni_x, ignore_index=True), np.vstack(yeni_vek)

    eski, birlesik = np.zeros(len(t)), np.zeros(len(t))
    for kat in t.kat.unique():
        e = (t.kat != kat).values
        eski[~e] = clone(oylama).fit(X[e], y[e]).predict_proba(X[~e])[:, 1]
        birlesik[~e] = (eski[~e] + siniflandirici().fit(X_vek[e], y[e]).predict_proba(X_vek[~e])[:, 1]) / 2
    o_tam, v_tam = clone(oylama).fit(X, y), siniflandirici().fit(X_vek, y)
    q_eski = o_tam.predict_proba(yeni_x)[:, 1]
    q_yeni = (q_eski + v_tam.predict_proba(yeni_vek)[:, 1]) / 2

    satir = []
    for ad, p, q in (("Göz ve baş ölçümleri (eski)", eski, q_eski), ("Ölçümler + yüz vektörü", birlesik, q_yeni)):
        p, q = bir_dakika(p, t), pd.Series(q).groupby(yeni.kisi.values).mean()
        satir += [{"Model": ad, "Eşik": e, "Yakalanan uykulu (RLDD)": (p[y] > e).mean(), "Yanlış alarm (RLDD uyanık)": (p[~y] > e).mean(), "Uykulu denen ilgili kişi (DAiSEE)": (q > e).mean()} for e in ESIKLER]
    s = pd.DataFrame(satir)
    print(yeni.kisi.nunique(), "DAiSEE kişisi\n", s.round(3).to_string(index=False))
    s.round(3).to_csv(CIKTI / "derin_esik.csv", index=False)

    y_s, e_s = s[s.Model == "Ölçümler + yüz vektörü"], s[(s.Model == "Göz ve baş ölçümleri (eski)") & np.isclose(s["Eşik"], ESKI_ESIK)].iloc[0]
    uygun = y_s[(y_s["Uykulu denen ilgili kişi (DAiSEE)"] <= e_s["Uykulu denen ilgili kişi (DAiSEE)"]) & (y_s["Yanlış alarm (RLDD uyanık)"] <= e_s["Yanlış alarm (RLDD uyanık)"])]
    eski_yakalanan = e_s["Yakalanan uykulu (RLDD)"]
    if uygun.empty or uygun["Yakalanan uykulu (RLDD)"].iloc[0] <= eski_yakalanan:
        print(f"Karar: yüz vektörü canlıya alınmaz (eski model 0,65'te {eski_yakalanan:.3f} yakalıyor)")
        return
    esik = float(uygun["Eşik"].iloc[0])
    print(f"Karar: yüz vektörü canlıya alınır, eşik {esik} (yakalanan {uygun['Yakalanan uykulu (RLDD)'].iloc[0]:.3f}, eski {eski_yakalanan:.3f})")
    joblib.dump({"model": v_tam, "esik": esik, "kaynak": a.model.name, "vektor": 768}, KOK / "modeller" / "yorgunluk_vektor.joblib")


if __name__ == "__main__":
    main()

"""Göz kırpmanın biçimini anlatan yeni ölçümler (oznitelik.DINAMIK) yorgunluk modeline bir şey katıyor mu?

    python yorgunluk/dinamik.py --olcum veri/rldd_olcum

Seçim test kişilerine bakmadan yapılır (iç içe çapraz doğrulama):
1. Ortam süzgeci: RLDD'nin uyanık kişileriyle DAiSEE'nin ilgili kişilerini 0,70'ten iyi ayıran ölçüm uykuyu değil ortamı anlatır,
   aday olamaz (eski ölçümler de böyle seçildi; yorgunluk/esik.py). DAiSEE kişileri RLDD'nin test katlarıyla ilgisizdir.
2. Her dış katta yalnızca eğitim kişileriyle: mevcut ölçümlerden başlanır, iç döngüde (kişiler ayrı, GroupKFold 4) ROC-AUC'yi en
   az 0,002 artıran yeni ölçüm eklenir; artış kalmayınca durulur (ileri seçim).
3. Seçilen ölçümlerle eğitilen model dış katın hiç görülmemiş kişilerinde sınanır; eski ölçümlerle aynı katlarda karşılaştırılır.
Canlı model için seçim, aynı yolla bütün kişilerde yapılır; raporlanan başarı dış katlardan gelir.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from egit import CIKTI, bir_dakika, oylama, yukle
from esik import daisee
from oznitelik import EN_AZ_YUZ, KAPALI_ESIK, KAYMA_SN, NORMAL_SN, PENCERE_SN, SECILI

ORTAM_SINIR, EN_AZ_KAZANC = 0.70, 0.002
# Yorgun kişide göz kapağı yavaş iner ve kalkar, genliğin hıza oranı (AVR, Johns 2007) büyür, yarım saniyeyi aşan kapanmalar
# ve başın öne düşmesi sıklaşır. Denenip katkı göstermediği için canlı koda (oznitelik.py) alınmadı.
DINAMIK = ["kapanma_hizi", "acilma_hizi", "avr", "uzun_kapanma_dk", "kirpma_araligi_cv", "ear_yavas_std", "bas_dusme_dk"]


def _parcalar(maske: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate(([0], maske.astype(int), [0])))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def dinamik(p: pd.DataFrame) -> list[float] | None:
    """Kapanma/açılma hızı (açık göz düzeyi / sn), AVR (sn), 0,5 sn'yi aşan kapanma ve baş düşmesi sayısı (dakikada),
    kırpma aralıklarının değişkenliği, 2 sn'lik ortalamanın sapması (yavaş göz kapağı düşmesi). Pencere oznitelik.py'deki gibi süzülür."""
    if len(p) < 30 or p.yuz.mean() < EN_AZ_YUZ:
        return None
    dt, q = float(np.median(np.diff(p.t))), p[p.yuz > 0]
    e = q.ear.values / (np.percentile(q.ear, 90) + 1e-6)
    pitch = q.pitch.values - np.median(q.pitch)
    dakika, v, parca, n = len(e) * dt / 60, np.diff(e) / dt, _parcalar(e < KAPALI_ESIK), max(1, round(0.3 / dt))
    kapan, acil, avr = [], [], []
    for a, b in parca:
        if a == 0 or b == len(e):
            continue
        h = -v[max(0, a - n) : b].min(initial=0)
        kapan.append(h)
        acil.append(v[a : min(len(v), b + n)].max(initial=0))
        if h > 0:
            avr.append((e[max(0, a - n) : a].max() - e[a:b].min()) / h)
    ara = np.diff(np.array([a for a, _ in parca], float) * dt)
    yavas = pd.Series(e).rolling(max(1, round(2 / dt)), min_periods=1).mean().values
    dusme = _parcalar(np.abs(pitch - pd.Series(pitch).rolling(max(1, round(5 / dt)), min_periods=1, center=True).median().values) > 8)
    return [
        float(np.median(kapan)) if kapan else 0.0, float(np.median(acil)) if acil else 0.0, float(np.median(avr)) if avr else 0.0,
        sum(b - a >= 0.5 / dt for a, b in parca) / dakika, float(ara.std() / ara.mean()) if len(ara) > 1 else 0.0, float(yavas.std()),
        len(dusme) / dakika,
    ]  # fmt: skip


def ek_pencereler(d: pd.DataFrame) -> pd.DataFrame:
    satir = []
    for bas in np.arange(0, max(d.t.max() - PENCERE_SN, 0) + 1, KAYMA_SN):
        if (o := dinamik(d[(d.t >= bas) & (d.t < bas + PENCERE_SN)])) is not None:
            satir.append([bas, *o])
    return pd.DataFrame(satir, columns=["bas", *DINAMIK])


def ek_yukle(klasor: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """egit.yukle ile aynı pencereler, yanına yeni ölçümler; normal de aynı yolla (durum 5'in ilk 2 dakikası)."""
    t, normal = yukle(klasor)
    parca, ek_normal = [], {}
    for y in sorted(klasor.rglob("kat*_kisi*_durum*.csv.gz")):
        _, kisi, durum = re.match(r"kat(\d+)_kisi(.+?)(?:p\d)?_durum(\d+)", y.name).groups()
        d = pd.read_csv(y)
        parca.append(ek_pencereler(d).assign(kisi=kisi, durum=int(durum)))
        if durum == "5" and kisi not in ek_normal and len(n := ek_pencereler(d[d.t < NORMAL_SN])):
            ek_normal[kisi] = n[DINAMIK].mean()
    ek = pd.concat(parca, ignore_index=True)  # yukle ile aynı dosya sırası ve aynı pencereler (bir kişinin parçalı videoları var)
    assert (ek[["kisi", "durum", "bas"]].values == t[["kisi", "durum", "bas"]].values).all()
    return pd.concat([t, ek[DINAMIK]], axis=1), normal.join(pd.DataFrame(ek_normal).T)


def tablo(p: pd.DataFrame, normal: pd.DataFrame, olcum: list[str]) -> pd.DataFrame:
    x = p[olcum].reset_index(drop=True)
    return pd.concat([x, (x - normal[olcum].values).add_suffix("_fark")], axis=1)


def ic_auc(t: pd.DataFrame, normal: pd.DataFrame, y: np.ndarray, olcum: list[str]) -> float:
    X, s = tablo(t, normal, olcum), np.zeros(len(t))
    for e, d in GroupKFold(4).split(X, y, t.kisi):
        s[d] = clone(oylama()).fit(X.iloc[e], y[e]).predict_proba(X.iloc[d])[:, 1]
    return roc_auc_score(y, s)


def sec(t: pd.DataFrame, normal: pd.DataFrame, y: np.ndarray, adaylar: list[str], iz: list) -> list[str]:
    olcum, kalan, en_iyi = list(SECILI), list(adaylar), ic_auc(t, normal, y, SECILI)
    iz.append(("başlangıç", round(en_iyi, 4)))
    while kalan:
        puan = {a: ic_auc(t, normal, y, [*olcum, a]) for a in kalan}
        a = max(puan, key=puan.get)
        if puan[a] - en_iyi < EN_AZ_KAZANC:
            break
        olcum, en_iyi = [*olcum, a], puan[a]
        kalan.remove(a)
        iz.append((a, round(en_iyi, 4)))
    return olcum


def olc(ad: str, y: np.ndarray, s: np.ndarray, t: pd.DataFrame) -> dict:
    return {"Ölçümler": ad, "Doğruluk": accuracy_score(y, s > 0.5), "F1 (macro)": f1_score(y, s > 0.5, average="macro"), "ROC-AUC": roc_auc_score(y, s),
            "1 dk doğruluk": accuracy_score(y, bir_dakika(s, t) > 0.5), "1 dk ROC-AUC": roc_auc_score(y, bir_dakika(s, t))}  # fmt: skip


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--olcum", type=Path, required=True)
    a = a.parse_args()
    t, normal = ek_yukle(a.olcum)
    t = t[(t.durum != 5) & t.kisi.isin(normal.index)].reset_index(drop=True)
    y, kn = (t.durum == 10).values.astype(int), normal.loc[t.kisi].reset_index(drop=True)

    ilk = pd.concat([ek_pencereler(g[(g.t >= 60) & (g.t < 120)].assign(t=lambda x: x.t - 60)) for _, g in daisee("secim", False).groupby("kisi")])
    uyanik = t[y == 0]
    ortam = {o: roc_auc_score(np.r_[np.zeros(len(uyanik)), np.ones(len(ilk))], np.r_[uyanik[o], ilk[o]]) for o in DINAMIK}
    ortam = {o: max(v, 1 - v) for o, v in ortam.items()}
    uyku = {o: roc_auc_score(y, t[o]) for o in DINAMIK}
    uyku = {o: max(v, 1 - v) for o, v in uyku.items()}
    adaylar = [o for o in DINAMIK if ortam[o] <= ORTAM_SINIR]
    pd.DataFrame({"Uykuyu ayırma (AUC)": uyku, "Ortamı ayırma (AUC)": ortam}).round(3).assign(Aday=[o in adaylar for o in DINAMIK]).rename_axis("Ölçüm").to_csv(CIKTI / "dinamik_ortam.csv")
    print("Ortam süzgecini geçen:", adaylar, flush=True)

    eski, yeni, secimler = np.zeros(len(t)), np.zeros(len(t)), []
    for k in sorted(t.kat.unique()):
        e, d = (t.kat != k).values, (t.kat == k).values
        iz: list = []
        olcum = sec(t[e].reset_index(drop=True), kn[e].reset_index(drop=True), y[e], adaylar, iz)
        secimler.append({"Dış kat": k, "Seçilen yeni ölçümler": ", ".join(o for o in olcum if o not in SECILI) or "-", "İç döngü AUC": " → ".join(f"{a} {b}" for a, b in iz)})
        print(secimler[-1], flush=True)
        for s, ol in ((eski, SECILI), (yeni, olcum)):
            X = tablo(t, kn, ol)
            s[d] = clone(oylama()).fit(X[e], y[e]).predict_proba(X[d])[:, 1]
    sonuc = pd.DataFrame([olc("Mevcut 11 ölçüm", y, eski, t), olc("+ iç döngüde seçilen yeni ölçümler", y, yeni, t)])

    r, kisiler, fark = np.random.default_rng(0), t.kisi.unique(), []
    yer = {k: np.flatnonzero(t.kisi.values == k) for k in kisiler}
    for _ in range(2000):
        i = np.concatenate([yer[k] for k in r.choice(kisiler, len(kisiler))])
        if y[i].min() != y[i].max():
            fark.append(roc_auc_score(y[i], yeni[i]) - roc_auc_score(y[i], eski[i]))
    sonuc["AUC farkı %95"] = ["", f"{np.percentile(fark, 2.5):+.3f} / {np.percentile(fark, 97.5):+.3f}"]
    sonuc.round(3).to_csv(CIKTI / "dinamik.csv", index=False)
    pd.DataFrame(secimler).to_csv(CIKTI / "dinamik_secim.csv", index=False)
    iz = []
    canli = sec(t, kn, y, adaylar, iz)
    print(sonuc.round(3).to_string(index=False), "\nBütün kişilerle seçim (canlı):", [o for o in canli if o not in SECILI], iz)
    pd.DataFrame({"olcum": canli}).to_csv(CIKTI / "dinamik_canli.csv", index=False)


if __name__ == "__main__":
    main()

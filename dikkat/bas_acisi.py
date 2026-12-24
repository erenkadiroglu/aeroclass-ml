"""Başını çeviren kişi: kendi alışılmış yönünden kaç derece uzaklaşınca "başka yöne bakıyor" denmeli? (DAiSEE)

    python dikkat/bas_acisi.py --veri veri/daisee

Kişinin normali ilk 6 klibidir (1 dakika). Kalan kliplerde, canlıdaki kuralın aynısı sınanır: 5 saniyenin %60'ından fazlasında açı
eşiğin üstündeyse kural tetiklenir.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from oznitelik import HIZ

CIKTI = Path(__file__).resolve().parents[1] / "sonuclar" / "dikkat"


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--veri", type=Path, required=True)
    a = a.parse_args()
    e = pd.read_csv(a.veri / "etiket.csv", dtype={"klip": str, "kisi": str}).sort_values("klip")
    z, satir, n = np.load(a.veri / "olcum.npz"), [], 5 * HIZ
    for _, g in e.groupby("kisi"):
        if len(g) < 12:
            continue
        normal = np.nanmedian(np.concatenate([z[k][:, 0] for k in g.klip[:6]]))
        for k, ilgi in zip(g.klip[6:], g.Engagement[6:], strict=True):
            sapma = np.abs(z[k][:, 0] - normal)
            if len(sapma) >= n:
                satir.append([ilgi <= 1, *(max(np.convolve(sapma > d, np.ones(n) / n, "valid")) > 0.6 for d in (15, 20, 25, 30))])
    d = pd.DataFrame(satir, columns=["dusuk", 15, 20, 25, 30])
    s = pd.DataFrame([{"Açı (derece)": k, "Tetiklenen ilgili klip": d[~d.dusuk][k].mean(), "Tetiklenen düşük ilgili klip": d[d.dusuk][k].mean()} for k in (15, 20, 25, 30)]).round(4)
    print(f"{(~d.dusuk).sum()} ilgili, {d.dusuk.sum()} düşük ilgili klip\n{s.to_string(index=False)}")
    s.to_csv(CIKTI / "bas_acisi.csv", index=False)


if __name__ == "__main__":
    main()

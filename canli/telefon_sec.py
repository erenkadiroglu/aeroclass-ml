"""Telefon için YOLO girdi boyutu ve güven eşiği seçimi. Seçim ve rapor ayrı fotoğraflarda yapılır.

canli/telefon_testi.py her boyut için kişi başına en yüksek telefon güvenini yazar. COCO fotoğrafları rastgele ikiye bölünür
(tohum 0): seçim yarısında, yanlış alarm %1,5'i geçmeden en çok telefonu yakalayan (boyut, eşik) seçilir; sonuç hiç
bakılmamış test yarısında raporlanır. Eski ayar (640 piksel, 0,35) aynı test yarısında karşılaştırılır.

    python canli/telefon_sec.py --veri veri/coco
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parents[1]
YANLIS_SINIR = 0.015
ESIKLER = np.round(np.arange(0.15, 0.61, 0.05), 2)


def olc(r: pd.DataFrame, e: float) -> tuple[float, float]:
    return float((r.guven[r.telefon] > e).mean()), float((r.guven[~r.telefon] > e).mean())


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--veri", type=Path, default=KOK / "veri" / "coco")
    a.add_argument("--yolo", default="yolo26x")
    a = a.parse_args()
    ham = {int(f.stem.rsplit("_", 1)[1]): pd.read_csv(f) for f in sorted(a.veri.glob(f"telefon_ham_{a.yolo}_*.csv"))}
    resimler = np.array(sorted(next(iter(ham.values())).resim.unique()))
    secim = set(np.random.default_rng(0).permutation(resimler)[: len(resimler) // 2])
    aday = []
    for boyut, r in ham.items():
        s = r[r.resim.isin(secim)]
        for e in ESIKLER:
            y, f = olc(s, e)
            aday.append({"Boyut": boyut, "Eşik": e, "Seçim: yakalanan": y, "Seçim: yanlış alarm": f})
    aday = pd.DataFrame(aday)
    uygun = aday[aday["Seçim: yanlış alarm"] <= YANLIS_SINIR].sort_values(["Seçim: yakalanan", "Boyut"], ascending=[False, True])
    sec = uygun.iloc[0]
    satir = []
    for ad, boyut, e in (("Eski ayar", 640, 0.35), ("Seçilen", int(sec.Boyut), float(sec["Eşik"]))):
        t = ham[boyut][~ham[boyut].resim.isin(secim)]
        y, f = olc(t, e)
        satir.append({"Ayar": ad, "Boyut": boyut, "Eşik": e, "Yakalanan": round(y, 3), "Yanlış alarm": round(f, 3), "Telefonlu kişi": int(t.telefon.sum()), "Telefonsuz kişi": int((~t.telefon).sum())})
    sonuc = pd.DataFrame(satir)
    sonuc.to_csv(KOK / "sonuclar" / "dikkat" / "telefon_secim.csv", index=False)
    aday.round(3).to_csv(KOK / "sonuclar" / "dikkat" / "telefon_adaylar.csv", index=False)
    print(f"Seçim yarısında en iyi (yanlış alarm ≤ %{100 * YANLIS_SINIR:g}):\n{uygun.head(5).round(3).to_string(index=False)}\n\nTest yarısı:\n{sonuc.to_string(index=False)}")


if __name__ == "__main__":
    main()

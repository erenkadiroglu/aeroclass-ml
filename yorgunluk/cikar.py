"""UTA-RLDD videolarından yüz ölçümlerini çıkarır. Görüntü kaydedilmez, yalnızca sayılar yazılır.

    python yorgunluk/cikar.py --kok /kaggle/input/... --cikti /kaggle/working/olcum --kat 1

Kaldığı yerden devam eder: çıktısı olan video atlanır. Etiketler dosya adından gelir (0 uyanık, 5 az dikkatli, 10 uykulu).
"""

from __future__ import annotations

import argparse
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from yuz import SUTUNLAR, YuzOlcer, model_yolu

UZANTI = {".mp4", ".mov", ".avi", ".m4v", ".mkv", ".3gp"}
HEDEF_FPS = 15
EN_BUYUK_KENAR = 640


def videolar(kok: Path) -> pd.DataFrame:
    satir = []
    for y in sorted(p for p in kok.rglob("*") if p.suffix.lower() in UZANTI):
        durum = re.match(r"^(10|5|0)(?!\d)", y.stem)
        kat = re.search(r"fold[ _-]*(\d)", str(y.relative_to(kok)), re.I)
        satir.append({"yol": str(y), "kisi": y.parent.name, "durum": int(durum[1]) if durum else -1, "kat": int(kat[1]) if kat else 0, "mb": y.stat().st_size / 1e6})
    return pd.DataFrame(satir)


def isle(v: dict, cikti: Path, model: Path, sure_dk: float) -> str:
    hedef = cikti / f"kat{v['kat']}_kisi{v['kisi']}_durum{v['durum']}.csv.gz"
    if hedef.exists():
        return f"var     {hedef.name}"
    cv2.setNumThreads(1)
    basla, k = time.time(), cv2.VideoCapture(v["yol"])
    fps = k.get(cv2.CAP_PROP_FPS)
    fps = fps if 5 < fps < 121 else 30.0
    adim, olcer, satir, i = max(1, round(fps / HEDEF_FPS)), YuzOlcer(model), [], 0
    while k.grab() and i / fps < sure_dk * 60:
        if i % adim == 0:
            tamam, kare = k.retrieve()
            if tamam:
                o = EN_BUYUK_KENAR / max(kare.shape[:2])
                if o < 1:
                    kare = cv2.resize(kare, None, fx=o, fy=o, interpolation=cv2.INTER_AREA)
                satir.append(olcer.olc(kare, i / fps)[0])
        i += 1
    k.release()
    olcer.kapat()
    if not satir:
        return f"BOŞ     {v['yol']}"
    d = pd.DataFrame(satir, columns=SUTUNLAR).astype(np.float32).round(4)
    gecici = hedef.with_suffix(".tmp")
    d.to_csv(gecici, index=False, compression="gzip")
    gecici.rename(hedef)
    return f"tamam   {hedef.name}  {len(d)} kare, yüz %{100 * d.yuz.mean():.0f}, {i / fps / 60:.1f} dk video, {time.time() - basla:.0f} sn"


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--kok", type=Path, required=True)
    a.add_argument("--cikti", type=Path, required=True)
    a.add_argument("--kat", type=int, default=0, help="yalnızca bu kat (0 = hepsi)")
    a.add_argument("--en-cok", type=int, default=0, help="deneme için ilk N video")
    a.add_argument("--sure-dk", type=float, default=10)
    a = a.parse_args()
    a.cikti.mkdir(parents=True, exist_ok=True)
    v = videolar(a.kok)
    if v.empty:
        raise SystemExit(f"Video bulunamadı: {a.kok}")
    v.to_csv(a.cikti / "videolar.csv", index=False)
    print(v.groupby(["kat", "durum"]).agg(video=("yol", "size"), kisi=("kisi", "nunique"), mb=("mb", "sum")).round(0).to_string(), flush=True)
    v = v[(v.durum >= 0) & ((a.kat == 0) | (v.kat == a.kat))]
    v = v.head(a.en_cok) if a.en_cok else v
    model = model_yolu(a.cikti.parent / "model")
    with ProcessPoolExecutor(os.cpu_count()) as h:
        isler = [h.submit(isle, s, a.cikti, model, a.sure_dk) for s in v.to_dict("records")]
        for n, g in enumerate(isler, 1):
            try:
                print(f"[{n}/{len(isler)}]", g.result(), flush=True)
            except Exception as e:  # tek bozuk video tüm geceyi durdurmasın
                print(f"[{n}/{len(isler)}] HATA", v.iloc[n - 1].yol, repr(e), flush=True)


if __name__ == "__main__":
    main()

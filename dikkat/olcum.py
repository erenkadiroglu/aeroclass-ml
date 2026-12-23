"""DAiSEE (15 GB) kliplerini tek tek çekip ölçer; video diske kalıcı yazılmaz, yalnızca sayılar saklanır.

    python dikkat/olcum.py --cikti veri/daisee

Çıktı: olcum.npz (klip başına baş açısı ve yüz kası dizileri) + etiket.csv (kişi, resmi küme, dört etiket).
Kaldığı yerden devam eder. Her klip yaklaşık 10 saniyedir; saniyede 6 kare ölçülür.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "yorgunluk"))
import uzaktan  # noqa: E402
from oznitelik import HAM, HIZ  # noqa: E402
from yuz import YuzOlcer, model_yolu  # noqa: E402

uzaktan.ADRES = "https://www.kaggle.com/api/v1/datasets/download/olgaparfenova/daisee"
KUMELER = {"TrainLabels": "egitim", "ValidationLabels": "dogrulama", "TestLabels": "test"}


def liste() -> pd.DataFrame:
    z = zipfile.ZipFile(io.BufferedReader(uzaktan.UzakDosya(), 1 << 20))
    etiket = []
    for ad in z.namelist():
        if Path(ad).stem in KUMELER and ad.endswith(".csv"):
            e = pd.read_csv(io.BytesIO(z.read(ad)))
            etiket.append(e.rename(columns=str.strip).assign(kume=KUMELER[Path(ad).stem]))
    e = pd.concat(etiket, ignore_index=True)
    e["klip"] = e.ClipID.str.split(".").str[0]
    v = pd.DataFrame([{"klip": Path(i.filename).stem, "yol": i.filename, "bas": i.header_offset, "sikisik": i.compress_size, "yontem": i.compress_type, "crc": i.CRC} for i in z.infolist() if i.filename.lower().endswith((".avi", ".mp4"))])
    return e.merge(v, on="klip").assign(kisi=lambda d: d.klip.str[:6])


def isle(v: dict, gecici: Path, model: Path) -> str:
    hedef = gecici / f"{v['klip']}.npy"
    if hedef.exists():
        return "var"
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(prefix="daisee_") as g:
        yerel = Path(g) / ("klip" + Path(v["yol"]).suffix)
        uzaktan.indir(v, yerel)
        k, olcer, satir, i = cv2.VideoCapture(str(yerel)), YuzOlcer(model), [], 0
        fps = k.get(cv2.CAP_PROP_FPS) or 30
        adim = max(1, round(fps / HIZ))
        while k.grab():
            if i % adim == 0:
                tamam, kare = k.retrieve()
                if tamam:
                    olcer.olc(kare, i / fps)
                    satir.append(olcer.ham or [np.nan] * HAM)
            i += 1
        k.release()
        olcer.kapat()
    np.save(hedef, np.array(satir, np.float32).reshape(-1, HAM))
    return "tamam"


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--cikti", type=Path, required=True)
    a.add_argument("--isci", type=int, default=os.cpu_count())
    a = a.parse_args()
    gecici = a.cikti / "klipler"
    gecici.mkdir(parents=True, exist_ok=True)
    v, model = liste(), model_yolu(a.cikti.parent / "model")
    with ProcessPoolExecutor(a.isci) as h:
        isler = {h.submit(isle, s, gecici, model): s["klip"] for s in v.to_dict("records")}
        for n, g in enumerate(as_completed(isler), 1):
            if g.exception():
                print("HATA", isler[g], repr(g.exception()), flush=True)
            elif n % 200 == 0:
                print(f"{n}/{len(isler)}", flush=True)
    v = v[[(gecici / f"{k}.npy").exists() for k in v.klip]]
    np.savez_compressed(a.cikti / "olcum.npz", **{k: np.load(gecici / f"{k}.npy") for k in v.klip})
    v[["klip", "kisi", "kume", "Boredom", "Engagement", "Confusion", "Frustration"]].to_csv(a.cikti / "etiket.csv", index=False)


if __name__ == "__main__":
    main()

"""Kişi bulmada hangi YOLO? COCO val2017'den rastgele fotoğraflarda yalnızca "kişi" sınıfı, standart COCO ölçütleriyle.

    python canli/yolo_karsilastir.py --veri veri/coco --modeller yolov8m.pt yolo11m.pt yolo26m.pt

Bu fotoğrafları modellerin hiçbiri eğitimde görmedi. AP: farklı örtüşme eşiklerinde (0,50-0,95) ortalama kesinlik; AP50: kutu
yarıdan fazla örtüşünce doğru sayılır. Sayım hatası canlıdaki gibi ölçülür: güven 0,35 ve 32×32 pikselden büyük kişiler.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import random
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from telefon_testi import indir

KOK = Path(__file__).resolve().parents[1]
CANLI_GUVEN, EN_KUCUK = 0.35, 32 * 32


def main() -> None:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from ultralytics import YOLO

    a = argparse.ArgumentParser()
    a.add_argument("--veri", type=Path, default=KOK / "veri" / "coco")
    a.add_argument("--modeller", nargs="+", default=["yolov8m.pt", "yolo11m.pt", "yolo26m.pt", "yolo26l.pt", "yolo26x.pt", "rtdetr-l.pt"])
    a.add_argument("--sayi", type=int, default=500)
    a.add_argument("--boyut", type=int, default=640, help="YOLO girdi boyutu; 640 dışındakiler yolo_<boyut>.csv'ye yazılır")
    a = a.parse_args()
    a.veri.mkdir(parents=True, exist_ok=True)
    indir("annotations/annotations_trainval2017.zip", a.veri / "etiket.zip")
    yol = a.veri / "instances_val2017.json"
    if not yol.exists():
        yol.write_bytes(zipfile.ZipFile(a.veri / "etiket.zip").read("annotations/instances_val2017.json"))
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(yol))
    resimler = sorted(random.Random(0).sample(sorted(gt.getImgIds()), a.sayi))  # kişi olsun olmasın: gerçek dağılım
    ad = {i: gt.imgs[i]["file_name"] for i in resimler}
    with ThreadPoolExecutor(12) as h:
        list(h.map(lambda i: indir("val2017/" + ad[i], a.veri / ad[i]), resimler))
    gercek = np.array([sum(1 for e in gt.loadAnns(gt.getAnnIds(imgIds=i, catIds=[1], iscrowd=False)) if e["area"] >= EN_KUCUK) for i in resimler])
    print(f"{len(resimler)} fotoğraf, {(gercek > 0).sum()} tanesinde kişi var, toplam {gercek.sum()} kişi", flush=True)

    satir = []
    for m in a.modeller:
        model, tahmin, sayi, sure = YOLO(m), [], [], []
        model.predict(a.veri / ad[resimler[0]], imgsz=a.boyut, verbose=False)  # ısınma
        for i in resimler:
            b = time.perf_counter()
            k = model.predict(a.veri / ad[i], classes=[0], conf=0.001, max_det=300, imgsz=a.boyut, verbose=False)[0].boxes.cpu().numpy()
            sure.append(time.perf_counter() - b)
            for (x1, y1, x2, y2), g in zip(k.xyxy, k.conf, strict=True):
                tahmin.append({"image_id": i, "category_id": 1, "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)], "score": float(g)})
            sayi.append(int(((k.conf >= CANLI_GUVEN) & ((k.xyxy[:, 2] - k.xyxy[:, 0]) * (k.xyxy[:, 3] - k.xyxy[:, 1]) >= EN_KUCUK)).sum()))
        with contextlib.redirect_stdout(io.StringIO()):
            d = COCOeval(gt, gt.loadRes(tahmin), "bbox")
            d.params.imgIds, d.params.catIds = resimler, [1]
            d.evaluate(), d.accumulate(), d.summarize()
        satir.append({
            "Model": Path(m).stem + ("" if a.boyut == 640 else f" ({a.boyut})"), "AP": d.stats[0], "AP50": d.stats[1], "AP (küçük)": d.stats[3], "AP (orta)": d.stats[4], "AP (büyük)": d.stats[5],
            "Bulunan (AR100)": d.stats[8], "Sayım hatası (MAE)": float(np.abs(np.array(sayi) - gercek).mean()),
            "Parametre (M)": sum(p.numel() for p in model.model.parameters()) / 1e6, "İşlemci süresi (ms)": 1000 * float(np.median(sure)),
        })  # fmt: skip
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in satir[-1].items()}, flush=True)
        pd.DataFrame(satir).round(3).to_csv(KOK / "sonuclar" / "canli" / ("yolo.csv" if a.boyut == 640 else f"yolo_{a.boyut}.csv"), index=False)
    print(pd.DataFrame(satir).round(3).to_string(index=False))


if __name__ == "__main__":
    main()

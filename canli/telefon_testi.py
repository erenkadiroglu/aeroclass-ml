"""YOLO26 kişinin elindeki telefonu ne kadar iyi buluyor? Fotoğraflar COCO val2017'dendir; YOLO bunları eğitimde görmedi.

    python canli/telefon_testi.py --veri veri/coco

Telefonlu kişi görünen bütün fotoğraflar ve telefonsuz 300 fotoğraf indirilir (yaklaşık 340 MB, büyük kısmı etiket dosyası).
"""

from __future__ import annotations

import argparse
import json
import random
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from calistir import KISI, KOK, TELEFON, elinde

ADRES = "https://s3.amazonaws.com/images.cocodataset.org/"


def indir(uzak: str, yerel: Path) -> None:
    if not yerel.exists():
        gecici = yerel.with_suffix(".indiriliyor")
        urllib.request.urlretrieve(ADRES + uzak, gecici)
        gecici.rename(yerel)


def kutu(b: list[float]) -> np.ndarray:
    return np.array([b[0], b[1], b[0] + b[2], b[1] + b[3]])


def main() -> None:
    from ultralytics import YOLO

    a = argparse.ArgumentParser()
    a.add_argument("--veri", type=Path, default=KOK / "veri" / "coco")
    a.add_argument("--yolo", default="yolo26x.pt")
    a.add_argument("--boyut", type=int, default=640, help="YOLO'nun girdi boyutu; büyüdükçe küçük telefonlar görünür, hız düşer")
    a.add_argument("--cikti", default="telefon.csv")
    a = a.parse_args()
    a.veri.mkdir(parents=True, exist_ok=True)
    indir("annotations/annotations_trainval2017.zip", a.veri / "etiket.zip")
    d = json.loads(zipfile.ZipFile(a.veri / "etiket.zip").read("annotations/instances_val2017.json"))
    ad, kisi, telefon = {i["id"]: i["file_name"] for i in d["images"]}, {}, {}
    for e in d["annotations"]:
        if e["category_id"] == 1 and not e["iscrowd"] and e["area"] > 96 * 96:
            kisi.setdefault(e["image_id"], []).append(kutu(e["bbox"]))
        elif e["category_id"] == 77:
            telefon.setdefault(e["image_id"], []).append(kutu(e["bbox"]))
    secilen = sorted(set(kisi) & set(telefon)) + random.Random(0).sample(sorted(set(kisi) - set(telefon)), 300)
    with ThreadPoolExecutor(12) as h:
        list(h.map(lambda i: indir("val2017/" + ad[i], a.veri / ad[i]), secilen))

    model, satir = YOLO(a.yolo), []
    for i in secilen:
        k = model.predict(a.veri / ad[i], classes=[KISI, TELEFON], conf=0.1, imgsz=a.boyut, verbose=False)[0].boxes.cpu().numpy()
        bulunan = [(b, g) for b, c, g in zip(k.xyxy, k.cls, k.conf, strict=True) if int(c) == TELEFON]
        for kk in kisi[i]:
            satir.append((i, any(elinde(t, kk) for t in telefon.get(i, [])), max((g for b, g in bulunan if elinde(b, kk)), default=0.0)))
    r = pd.DataFrame(satir, columns=["resim", "telefon", "guven"])
    r.to_csv(a.veri / f"telefon_ham_{Path(a.yolo).stem}_{a.boyut}.csv", index=False)  # kişi başına en yüksek telefon güveni (telefon_sec.py)
    var = r.telefon.values
    s = pd.DataFrame([{"Güven eşiği": e, "Yakalanan": (r.guven[var] > e).mean(), "Yanlış alarm": (r.guven[~var] > e).mean()} for e in (0.15, 0.25, 0.35, 0.5)]).round(3)
    print(f"{var.sum()} telefonlu, {(~var).sum()} telefonsuz kişi\n{s.to_string(index=False)}")
    s.to_csv(KOK / "sonuclar" / "dikkat" / a.cikti, index=False)


if __name__ == "__main__":
    main()

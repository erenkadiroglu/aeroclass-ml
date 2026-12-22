"""UTA-RLDD'yi (96 GB) diske toptan indirmeden işler: her video tek tek çekilir, ölçülür ve silinir.

    python yorgunluk/uzaktan.py --cikti veri/rldd_olcum

Kaggle'ın indirme bağlantısı parça parça okumayı destekler; zip'in içindeki tek bir videonun baytları istenir.
Kaldığı yerden devam eder. Kaggle hesabı gerekir (KAGGLE_USERNAME ve KAGGLE_KEY ortam değişkenleri).
"""

from __future__ import annotations

import argparse
import base64
import io
import os
import re
import struct
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from cikar import UZANTI, isle
from yuz import model_yolu

ADRES = "https://www.kaggle.com/api/v1/datasets/download/rishab260/uta-reallife-drowsiness-dataset"


class _Yonlendirme(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a):
        return None


class UzakDosya(io.RawIOBase):
    def __init__(self) -> None:
        self.konum = 0
        self.baglan()
        with self.parca(0, 0) as c:
            self.boyut = int(c.headers["Content-Range"].split("/")[1])

    def baglan(self) -> None:
        istek = urllib.request.Request(ADRES)
        if os.environ.get("KAGGLE_KEY"):
            kimlik = f"{os.environ['KAGGLE_USERNAME']}:{os.environ['KAGGLE_KEY']}".encode()
            istek.add_header("Authorization", "Basic " + base64.b64encode(kimlik).decode())
        try:
            urllib.request.build_opener(_Yonlendirme).open(istek, timeout=30)
        except urllib.error.HTTPError as e:
            if e.code not in (301, 302, 303, 307):
                raise
            self.adres = e.headers["Location"]
            return
        raise RuntimeError("Kaggle indirme bağlantısı vermedi")

    def parca(self, a: int, b: int):
        c = urllib.request.urlopen(urllib.request.Request(self.adres, headers={"Range": f"bytes={a}-{b}"}), timeout=120)
        if c.status != 206:
            raise RuntimeError("Sunucu parça okumayı desteklemiyor")
        return c

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.konum

    def seek(self, o: int, w: int = 0) -> int:
        self.konum = (0, self.konum, self.boyut)[w] + o
        return self.konum

    def readinto(self, b) -> int:
        n = min(len(b), self.boyut - self.konum)
        if n <= 0:
            return 0
        with self.parca(self.konum, self.konum + n - 1) as c:
            d = c.read()
        b[: len(d)] = d
        self.konum += len(d)
        return len(d)


def liste() -> pd.DataFrame:
    satir = []
    for z in zipfile.ZipFile(io.BufferedReader(UzakDosya(), 1 << 20)).infolist():
        y = Path(z.filename)
        m = re.match(r"^(10|5|0)(?:_(\d))?$", y.stem)
        if y.suffix.lower() not in UZANTI or not m:
            continue
        satir.append({"yol": z.filename, "kat": int(re.search(r"Fold(\d)", z.filename)[1]), "kisi": y.parent.name, "durum": int(m[1]), "parca": m[2] or "", "bas": z.header_offset, "sikisik": z.compress_size, "yontem": z.compress_type, "crc": z.CRC, "mb": z.file_size / 1e6})
    return pd.DataFrame(satir)


def indir(v: dict, hedef: Path) -> None:
    for deneme in range(5):
        try:
            u = UzakDosya()
            with u.parca(v["bas"], v["bas"] + 29) as c:
                ad, ek = struct.unpack("<HH", c.read(30)[26:30])
            a = v["bas"] + 30 + ad + ek
            ac = zlib.decompressobj(-15) if v["yontem"] == zipfile.ZIP_DEFLATED else None
            crc = 0
            with u.parca(a, a + v["sikisik"] - 1) as c, hedef.open("wb") as f:
                while d := c.read(1 << 20):
                    d = ac.decompress(d) if ac else d
                    crc = zlib.crc32(d, crc)
                    f.write(d)
                if ac:
                    d = ac.flush()
                    crc = zlib.crc32(d, crc)
                    f.write(d)
            if crc != v["crc"]:
                raise OSError("dosya bütünlüğü bozuk")
            return
        except Exception:
            if deneme == 4:
                raise
            time.sleep(20 * (deneme + 1))


def calis(v: dict, cikti: Path, model: Path, sure_dk: float) -> str:
    if (cikti / f"kat{v['kat']}_kisi{v['kisi']}{'p' + v['parca'] if v['parca'] else ''}_durum{v['durum']}.csv.gz").exists():
        return f"var     {v['yol']}"
    t = time.time()
    with tempfile.TemporaryDirectory(prefix="rldd_") as g:
        yerel = Path(g) / ("video" + Path(v["yol"]).suffix)
        indir(v, yerel)
        inen = time.time() - t
        s = isle({**v, "yol": str(yerel), "kisi": v["kisi"] + ("p" + v["parca"] if v["parca"] else "")}, cikti, model, sure_dk)
    return f"{s}, indirme {inen:.0f} sn"


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--cikti", type=Path, required=True)
    a.add_argument("--isci", type=int, default=os.cpu_count())
    a.add_argument("--en-cok", type=int, default=0)
    a.add_argument("--sure-dk", type=float, default=10)
    a = a.parse_args()
    a.cikti.mkdir(parents=True, exist_ok=True)
    v = liste()
    v.drop(columns=["bas", "sikisik", "yontem", "crc"]).round(1).to_csv(a.cikti / "videolar.csv", index=False)
    print(v.groupby(["kat", "durum"]).agg(video=("yol", "size"), kisi=("kisi", "nunique")).unstack().to_string(), flush=True)
    # Uyanık/uykulu önce: iş yarıda kalırsa ana problem yine de tamamlanmış olur.
    v = v.assign(sira=(v.durum == 5)).sort_values(["sira", "kat", "kisi"], kind="stable").drop(columns="sira")
    v = v.head(a.en_cok) if a.en_cok else v
    model = model_yolu(a.cikti.parent / "model")
    with ProcessPoolExecutor(a.isci) as h:
        isler = {h.submit(calis, s, a.cikti, model, a.sure_dk): s["yol"] for s in v.to_dict("records")}
        for n, g in enumerate(as_completed(isler), 1):
            try:
                print(f"[{n}/{len(isler)}]", g.result(), flush=True)
            except Exception as e:
                print(f"[{n}/{len(isler)}] HATA {isler[g]} {e!r}", flush=True)


if __name__ == "__main__":
    main()

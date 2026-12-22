"""RAF-DB (Li ve ark., 2017): 15.339 gerçek yüz fotoğrafı, 7 ifade.

Resmî eğitim/test ayrımı korunur. Eğitimin %15'i doğrulamaya ayrılır. Birebir aynı olan görüntüler ayıklanır:
eğitimle test arasında kopya varsa eğitimdekiler atılır, test kümesine dokunulmaz.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

KOK = Path(__file__).resolve().parents[1]
SINIFLAR = ["şaşkın", "korkmuş", "iğrenmiş", "mutlu", "üzgün", "kızgın", "nötr"]  # RAF-DB klasör sırası 1..7
TOHUM = 42


def raf_kok() -> Path:
    for aday in (os.environ.get("RAFDB"), KOK / "veri" / "rafdb"):
        if aday and Path(aday).exists():
            return Path(aday)
    bulunan = next(Path("/kaggle/input").rglob("DATASET/train"), None) if Path("/kaggle/input").exists() else None
    if bulunan is None:
        raise SystemExit("RAF-DB bulunamadı. RAFDB ortam değişkenine klasörü yazın.")
    return bulunan.parents[1]


def liste() -> pd.DataFrame:
    satir = []
    for kume in ("train", "test"):
        for yol in sorted((raf_kok() / "DATASET" / kume).rglob("*.jpg")):
            satir.append((str(yol), int(yol.parent.name) - 1, kume, hashlib.md5(yol.read_bytes()).hexdigest()))
    d = pd.DataFrame(satir, columns=["yol", "sinif", "kume", "ozet"])
    test_ozet = set(d[d.kume == "test"].ozet)
    e = d[(d.kume == "train") & ~d.ozet.isin(test_ozet)].drop_duplicates("ozet")
    a, v = train_test_split(e, test_size=0.15, stratify=e.sinif, random_state=TOHUM)
    return pd.concat([a.assign(kume="egitim"), v.assign(kume="dogrulama"), d[d.kume == "test"]], ignore_index=True)


if __name__ == "__main__":
    d = liste()
    print(pd.crosstab(d.sinif.map(dict(enumerate(SINIFLAR))), d.kume, margins=True))

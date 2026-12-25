"""KDEF (Lundqvist, Flykt ve Öhman, 1998): 70 kişinin poz verdiği 7 ifade; iki oturum, üç açı (Kaggle: chenrich/kdef-database).

Neden? RAF-DB internetten toplanmış fotoğraflardır; kızgın yüzlerin çoğu bağıran, ağzı açık yüzlerdir. Kameraya bakarak yapılan,
ağzı kapalı kaşları çatık bir kızgınlığı model iğrenme ya da üzüntü sanıyordu. KDEF gerçek insanların stüdyoda poz verdiği
fotoğraflardır; canlı sistemin karşılaştığı duruma RAF-DB'den yakındır.

- Fotoğraflar canlı programın yüz hattından geçirilir (MediaPipe noktaları, 640 piksele küçültme, canli/hizala.py). Model eğitimde
  de canlıda göreceği hizalamayı görür. Yüz bulunamayan fotoğraflar atılır.
- Bölme kişiye göredir: 40 kişi eğitim, 10 kişi doğrulama, 20 kişi test. Kaggle kopyasında dosya adları kişiyi söylemiyor
  (ön ek = kişi + oturum). Aynı kişinin iki oturumu, yüz tanıma vektörleriyle (FaceNet, VGGFace2) eşleştirildi: 140 ön ekin
  her biri tam bir karşılıklı en yakın eşe sahipti, 70 çift gözle de doğrulandı (kdef_kisiler.csv).

    python duygu/kdef.py        # hizalar ve küme sayılarını yazar
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from veri import KOK, SINIFLAR, TOHUM

KLASORLER = {"surprise": 0, "fear": 1, "disgust": 2, "happy": 3, "sad": 4, "angry": 5, "neutral": 6}
KISI_SAYISI = {"test": 20, "dogrulama": 10}


def kdef_kok() -> Path:
    for aday in (os.environ.get("KDEF"), KOK / "veri" / "kdef"):
        if aday and (Path(aday) / "happy").exists():
            return Path(aday)
    bulunan = next(Path("/kaggle/input").rglob("happy"), None) if Path("/kaggle/input").exists() else None
    if bulunan is None:
        raise SystemExit("KDEF bulunamadı. KDEF ortam değişkenine klasörü yazın.")
    return bulunan.parent


def hizala_hepsi(kaynak: Path, hedef: Path) -> int:
    """Her fotoğrafı canlı hattan geçirip hedef/<klasör>/<ad>.jpg olarak yazar. Atılan fotoğraf sayısını döndürür."""
    import cv2

    sys.path[:0] = [str(KOK / "canli"), str(KOK / "yorgunluk")]
    from hizala import hizala
    from yuz import AGIZ, SAG_GOZ, SOL_GOZ, YuzOlcer, model_yolu

    olcer, atilan = YuzOlcer(model_yolu(KOK / "modeller"), video=False), 0
    for klasor in KLASORLER:
        (hedef / klasor).mkdir(parents=True, exist_ok=True)
        for yol in sorted((kaynak / klasor).glob("*.jpg")):
            cikti = hedef / klasor / yol.name
            if cikti.exists():
                continue
            im = cv2.imread(str(yol))
            o = 640 / max(im.shape[:2]) if im is not None else 0
            n = olcer.olc(cv2.resize(im, None, fx=o, fy=o), 0)[1] if o else None
            if n is None:
                atilan += 1
                continue
            n = n / o
            cv2.imwrite(str(cikti), hizala(im, n[list(SAG_GOZ)].mean(0), n[list(SOL_GOZ)].mean(0), n[list(AGIZ)].mean(0)))
    olcer.kapat()
    return atilan


def kisiler() -> pd.Series:
    """kişi numarası -> küme. Tohum sabit; kişiler karıştırılıp ilk 20 test, sonraki 10 doğrulama olur."""
    k = np.random.default_rng(TOHUM).permutation(70)
    kume = np.array(["egitim"] * 70, dtype=object)
    kume[k[: KISI_SAYISI["test"]]] = "test"
    kume[k[KISI_SAYISI["test"] : KISI_SAYISI["test"] + KISI_SAYISI["dogrulama"]]] = "dogrulama"
    return pd.Series(kume)


def liste(hizali: Path | None = None) -> pd.DataFrame:
    hizali = hizali or KOK / "veri" / "kdef_hizali"
    if not (hizali / "happy").exists() or not any((hizali / "happy").iterdir()):
        print("KDEF hizalanıyor; atılan:", hizala_hepsi(kdef_kok(), hizali), flush=True)
    onek = pd.read_csv(Path(__file__).with_name("kdef_kisiler.csv")).set_index("onek").kisi
    kume = kisiler()
    satir = []
    for klasor, sinif in KLASORLER.items():
        for yol in sorted((hizali / klasor).glob("*.jpg")):
            k = int(onek[int(yol.stem.split("_")[0])])
            satir.append((str(yol), sinif, kume[k], k))
    return pd.DataFrame(satir, columns=["yol", "sinif", "kume", "kisi"])


if __name__ == "__main__":
    d = liste()
    print(pd.crosstab(d.sinif.map(dict(enumerate(SINIFLAR))), d.kume, margins=True))
    print("kişi:", d.groupby("kume").kisi.nunique().to_dict())

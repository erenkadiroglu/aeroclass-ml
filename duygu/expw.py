"""ExpW (Zhang ve ark., 2018): internetten toplanmış 91.793 yüz, aynı 7 ifade (Kaggle: shahzadabbas/expression-in-the-wild-expw-dataset).

Neden? KDEF'ten sonra en çok karışan çift korkmuş / şaşkın. Eğitimdeki korkmuş yüz sayısı az (RAF-DB 239, KDEF 240); ExpW 1.088
korkmuş yüz daha ekler. Yalnızca eğitime girer; seçim ve test RAF-DB ve KDEF'te kalır.

- Etiket dosyası: resim, yüz no, kutu (üst, sol, sağ, alt), yüz bulucunun güveni, ifade (0 kızgın, 1 iğrenmiş, 2 korkmuş, 3 mutlu,
  4 üzgün, 5 şaşkın, 6 nötr).
- Kenarı 48 pikselden küçük yüzler atılır. Her sınıftan en çok 4.000 yüz rastgele seçilir (tohum 42): mutlu ve nötr yüzlerin hepsi
  alınsaydı eğitim 3 kat uzar ve ağırlık zaten bol olan sınıflara kayardı.
- Yüz, kutunun iki katı bir pencereden canlı programın hattıyla hizalanır (MediaPipe + canli/hizala.py); yüz bulunamazsa atılır.
- Veri setleri internetten toplandığı için aynı fotoğraf ikisinde birden olabilir. RAF-DB ve KDEF'in doğrulama ve test yüzlerine
  benzeyen ExpW yüzleri atılır (FaceNet yüz vektörlerinin benzerliği 0,90 üstü); aksi hâlde test sonucu iyimser çıkardı.
  Fotoğraf parmak izi (dHash) burada işe yaramadı: yeniden hizalanan aynı fotoğraf birkaç piksel kayıyor.

    python duygu/expw.py --kaynak <açılmış origin klasörü> --etiket <label.lst>
"""

from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from veri import KOK, SINIFLAR, TOHUM

ESLE = {0: 5, 1: 2, 2: 1, 3: 3, 4: 4, 5: 0, 6: 6}  # ExpW etiketi -> SINIFLAR sırası
EN_COK, EN_KUCUK = 4000, 48
HEDEF = KOK / "veri" / "expw_hizali"


def secim(etiket: Path) -> pd.DataFrame:
    d = pd.read_csv(etiket, sep=" ", header=None, names=["resim", "no", "ust", "sol", "sag", "alt", "guven", "ifade"])
    d = d[(d.sag - d.sol >= EN_KUCUK) & (d.alt - d.ust >= EN_KUCUK)]
    d = d.assign(sinif=d.ifade.map(ESLE))
    secilen = [g.sample(min(len(g), EN_COK), random_state=TOHUM).index for _, g in d.groupby("sinif")]
    return d.loc[np.concatenate(secilen)].reset_index(drop=True)


_olcer = None


def _hizala(is_: tuple) -> str | None:
    import cv2

    global _olcer
    sys.path[:0] = [str(KOK / "canli"), str(KOK / "yorgunluk")]
    from hizala import hizala
    from yuz import AGIZ, SAG_GOZ, SOL_GOZ, YuzOlcer, model_yolu

    if _olcer is None:
        _olcer = YuzOlcer(model_yolu(KOK / "modeller"), video=False)
    yol, ust, sol, sag, alt, cikti = is_
    im = cv2.imread(yol)
    if im is None:
        return None
    w, h = sag - sol, alt - ust
    x0, y0 = max(0, int(sol - w / 2)), max(0, int(ust - h / 2))
    p = im[y0 : int(alt + h / 2), x0 : int(sag + w / 2)]
    if min(p.shape[:2]) < EN_KUCUK:
        return None
    o = 640 / max(p.shape[:2])
    n = _olcer.olc(cv2.resize(p, None, fx=o, fy=o), 0)[1]
    if n is None:
        return None
    n = n / o
    cv2.imwrite(cikti, hizala(p, n[list(SAG_GOZ)].mean(0), n[list(SOL_GOZ)].mean(0), n[list(AGIZ)].mean(0)))
    return cikti


def kimlik(yollar: list[str]) -> np.ndarray:
    """FaceNet (VGGFace2) yüz vektörleri, birim uzunlukta. Aynı fotoğrafın iki hizalaması 0,97 üstü benzer çıkar; farklı
    fotoğraflar RAF-DB testinde en çok 0,88 (kişi aynı olsa bile)."""
    import torch
    from facenet_pytorch.models import inception_resnet_v1 as irv
    from PIL import Image

    yukle = torch.load
    torch.load = lambda *a, **k: yukle(*a, **{**k, "weights_only": False})  # paketin kendi yayımladığı ağırlık dosyası
    try:
        m = irv.InceptionResnetV1(pretrained="vggface2").eval()
    finally:
        torch.load = yukle
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    m, parca = m.to(cihaz), []
    for i in range(0, len(yollar), 128):
        x = torch.stack([torch.from_numpy(np.asarray(Image.open(y).convert("RGB").resize((160, 160)), dtype=np.float32)).permute(2, 0, 1) for y in yollar[i : i + 128]])
        with torch.no_grad():
            parca.append(torch.nn.functional.normalize(m(((x - 127.5) / 128).to(cihaz)), dim=1).cpu())
    return torch.cat(parca).numpy()


def yakin(a: np.ndarray, b: np.ndarray, esik: float = 0.9) -> np.ndarray:
    """a'nın her satırı b'deki bir yüze esikten daha mı benzer?"""
    return np.concatenate([(a[i : i + 4096] @ b.T).max(1) > esik for i in range(0, len(a), 4096)]) if len(a) else np.zeros(0, bool)


def hazirla(kaynak: Path, etiket: Path, hedef: Path = HEDEF, isci: int = 4) -> pd.DataFrame:
    from kdef import liste as kdef_liste
    from veri import liste as raf_liste

    d = secim(etiket)
    for s in range(7):
        (hedef / str(s)).mkdir(parents=True, exist_ok=True)
    isler = [(str(kaynak / r.resim), r.ust, r.sol, r.sag, r.alt, str(hedef / str(r.sinif) / f"{Path(r.resim).stem}_{r.no}.jpg")) for r in d.itertuples()]
    with Pool(isci) as h:
        yazilan = h.map(_hizala, isler, chunksize=64)
    d = d.assign(yol=yazilan).dropna(subset=["yol"]).reset_index(drop=True)
    r, k = raf_liste(), kdef_liste()
    kopya = yakin(kimlik(d.yol.tolist()), kimlik(r[r.kume != "egitim"].yol.tolist() + k[k.kume != "egitim"].yol.tolist()))
    for y in d.yol[kopya]:
        Path(y).unlink()
    print(f"ExpW: {len(isler)} yüz seçildi, {len(isler) - len(d)} hizalanamadı, {kopya.sum()} RAF-DB / KDEF doğrulama-test kopyası atıldı", flush=True)
    return liste(hedef)


def liste(hedef: Path = HEDEF) -> pd.DataFrame:
    return pd.DataFrame([(str(y), int(y.parent.name), "egitim") for y in sorted(hedef.glob("*/*.jpg"))], columns=["yol", "sinif", "kume"])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--kaynak", type=Path, required=True)
    a.add_argument("--etiket", type=Path, required=True)
    a.add_argument("--isci", type=int, default=4)
    a = a.parse_args()
    d = hazirla(a.kaynak, a.etiket, isci=a.isci)
    print(d.sinif.map(dict(enumerate(SINIFLAR))).value_counts().to_string())

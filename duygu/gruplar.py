"""Sınıfta gösterilen dört ifade grubu (olumlu, nötr, şaşırmış, olumsuz) ne kadar doğru okunuyor?

Model yedi ifadeyle eğitilir ve seçilir; burada yeniden eğitim ya da seçim yoktur. Gruplar sonuçlara bakmadan, ifadelerin anlamına
göre belirlendi (canli/duygu_modeli.py, GRUPLAR): korkmuş şaşkınla, üzgün-kızgın-iğrenmiş birlikte. Bir grubun olasılığı üyelerinin
olasılıkları toplamıdır; canlı program da aynı hesabı yapar. Canlıdaki model grubu (cozunurluk_secilen.csv) ve önceki grup, RAF-DB ve
KDEF testinde, keskin ve 48/32 piksellik yüzlerde ölçülür (olasılıklar duygu/cozunurluk.py önbelleğinden). Hiç öğrenmeyen ölçüt:
eğitimde en sık grubu (olumlu) hep söyleyen. %95 aralık RAF-DB'de fotoğraf, KDEF'te kişi yeniden örneklenerek.

    python duygu/gruplar.py
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from cozunurluk import kumeler, olasilik
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from veri import KOK, SINIFLAR

sys.path.insert(0, str(KOK / "canli"))
from duygu_modeli import GRUP_ADLARI, grupla
from duygu_modeli import SINIFLAR as CANLI_SINIFLAR

SONUC = KOK / "sonuclar" / "duygu"
ONCEKI = "clip_vit_l_kdef + clip_vit_l_kdef_expw + clip_vit_kdef"


def aralik(dogru: np.ndarray, kisi: np.ndarray | None, r: np.random.Generator) -> str:
    if kisi is None:
        o = [dogru[r.integers(0, len(dogru), len(dogru))].mean() for _ in range(2000)]
    else:
        u = np.unique(kisi)
        yer = {x: np.flatnonzero(kisi == x) for x in u}
        o = [dogru[np.concatenate([yer[x] for x in r.choice(u, len(u))])].mean() for _ in range(2000)]
    return f"{np.percentile(o, 2.5):.3f} / {np.percentile(o, 97.5):.3f}"


def main() -> None:
    assert SINIFLAR == CANLI_SINIFLAR, "sınıf sırası farklı"
    k = kumeler()
    secilen = pd.read_csv(SONUC / "cozunurluk_secilen.csv").Model.iloc[0]
    r, satir = np.random.default_rng(0), []
    for grup_adi, grup in (("seçilen", secilen), ("önceki", ONCEKI)):
        for px in (None, 48, 32):
            p = {kume: np.mean([olasilik(m, px, k)[kume] for m in grup.split(" + ")], axis=0) for kume in ("test", "test_kdef")}
            for kume, ad, kisi in (("test", "RAF-DB", None), ("test_kdef", "KDEF", k["test_kdef"].kisi.values)):
                y7 = k[kume].sinif.values
                y4, t4 = grupla(np.eye(7)[y7]).argmax(1), grupla(p[kume]).argmax(1)
                s = {"Model": grup_adi, "Yüz (piksel)": px or "keskin", "Test": ad, "7 ifade doğruluk": accuracy_score(y7, p[kume].argmax(1)),
                     "4 grup doğruluk": accuracy_score(y4, t4), "4 grup %95": aralik(t4 == y4, kisi, r), "4 grup F1 (macro)": f1_score(y4, t4, average="macro"),
                     "Hep olumlu diyen": float(np.mean(y4 == GRUP_ADLARI.index("olumlu")))}
                s |= dict(zip(GRUP_ADLARI, recall_score(y4, t4, average=None, labels=range(4))))
                satir.append(s)
                if grup_adi == "seçilen" and px is None:
                    np.savetxt(SONUC / f"hata_matrisi_gruplar_{'raf' if kume == 'test' else 'kdef'}.csv", confusion_matrix(y4, t4, labels=range(4)), fmt="%d", delimiter=",")
    t = pd.DataFrame(satir).round(3)
    print(f"Canlıdaki grup: {secilen}\n", t.to_string(index=False))
    t.to_csv(SONUC / "gruplar.csv", index=False)


if __name__ == "__main__":
    main()

"""Uzaktaki öğrenci: yüz küçüldükçe ifade doğruluğu ne kadar düşüyor?

Canlıda yüz, kameradaki kendi piksel sayısıyla 100×100'e hizalanır (canli/hizala.py). Sınıfta Tapo C200'ün 1080p görüntüsünde
yüzler 2–5 metrede yaklaşık 48–80 pikseldir (canlıda 48'in altı okunmaz, `EN_KUCUK_YUZ`). Test fotoğrafları ise keskindir. Burada
gerçek test fotoğrafları, yüzün canlıdaki genişliği `px` olacak kadar küçültülüp yeniden 100×100'e büyütülür: hizalı fotoğrafta
yüz noktaları ortalama 95 piksel kaplar (RAF-DB ve KDEF testinden 258 yüz, MediaPipe), yani küçük kopya 100·px/95 piksel olur.
Küçültme alan ortalamasıyla (kameranın algılayıcısı gibi), büyütme doğrusal (warpAffine gibi) yapılır. Model değişmez; yalnızca
sınanır. Olasılıklar veri/duygu_olasilik/<ad>_px<px>.npz dosyasına yazılır (anahtarlar birlestir.py ile aynı).
Keskin hâl de canlıdaki gibi cv2 ile yeniden hesaplanır (<ad>_pxkeskin.npz).

    python duygu/cozunurluk.py --modeller clip_vit_kdef --boyutlar 32 48 64 80
    python duygu/cozunurluk.py --sec clip_vit_l_kdef clip_vit_kdef clip_vit_l_kdef_expw clip_vit_l_kdef_kucuk clip_vit_kdef_kucuk \
        --onceki clip_vit_l_kdef+clip_vit_l_kdef_expw+clip_vit_kdef

--sec: canlıdaki model grubu yeniden seçilir. Ölçüt (sonuçlardan önce yazıldı): doğrulamanın (RAF-DB + KDEF) keskin, 80, 64 ve 48
piksellik hâllerinde macro-F1 ortalaması, yani canlıdaki yüz aralığı. Açgözlü seçim birlestir.py ile aynıdır (en az 0,002 artış).
32 piksel bilgi içindir: seçilen grubun 32 pikseldeki doğrulama doğruluğu, eski grubun 48 pikseldekinden düşük değilse canlıda ifade
okunan en küçük yüz 32 piksele indirilebilir. Test her boyutta bir kez raporlanır, önceki gruba göre fark %95 aralığıyla verilir
(RAF-DB fotoğraf, KDEF kişi yeniden örneklenerek). Seçilen grup sonuclar/duygu/cozunurluk_secilen.csv dosyasına yazılır; canlı
program (canli/duygu_modeli.py, varsayilan) dosyaları bilgisayarda varsa bu grubu kullanır.
"""

from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from kdef import liste as kdef_liste
from veri import KOK, liste

ONBELLEK = KOK / "veri" / "duygu_olasilik"
YUZ_PIKSEL = 95  # 100×100 hizalı fotoğrafta yüz noktalarının genişliği


def kucult(bgr: np.ndarray, px: int | None) -> np.ndarray:
    """100×100 hizalı yüz → canlıda `px` piksel genişliğinde görülmüş gibi."""
    if px is None:
        return bgr
    r = max(8, round(bgr.shape[0] * px / YUZ_PIKSEL))
    return cv2.resize(cv2.resize(bgr, (r, r), interpolation=cv2.INTER_AREA), bgr.shape[1::-1], interpolation=cv2.INTER_LINEAR)


def kumeler() -> dict[str, pd.DataFrame]:
    d, k = liste(), kdef_liste()
    return {"dogrulama": d[d.kume == "dogrulama"], "test": d[d.kume == "test"], "dogrulama_kdef": k[k.kume == "dogrulama"], "test_kdef": k[k.kume == "test"]}


def olasilik(ad: str, px: int | None, k: dict[str, pd.DataFrame]) -> dict[str, np.ndarray]:
    yol = ONBELLEK / f"{ad}_px{px or 'keskin'}.npz"  # keskin hâl de canlıdaki gibi cv2 ile (eğitimdeki PIL değil)
    if yol.exists() and all(x in (o := np.load(yol)) for x in k):
        return {x: o[x] for x in k}
    import onnxruntime as ort

    m = KOK / "modeller" / f"duygu_{ad}.onnx"
    b = json.loads(m.with_suffix(".json").read_text(encoding="utf-8"))
    ort_, sapma = np.float32(b["ortalama"]), np.float32(b["sapma"])
    if "CUDAExecutionProvider" in ort.get_available_providers() and hasattr(ort, "preload_dlls"):
        ort.preload_dlls()  # Kaggle: CUDA kitaplıkları torch'un paketlerinden yüklenir
    s = ort.InferenceSession(str(m), providers=[p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()])
    sonuc = {}
    for kume, d in k.items():
        parca = []
        for i in range(0, len(d), 16):
            x = []
            for y in d.yol.iloc[i : i + 16]:
                g = cv2.cvtColor(cv2.resize(kucult(cv2.imread(str(y)), px), (b["boyut"],) * 2, interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
                x.append(((g.astype(np.float32) / 255 - ort_) / sapma).transpose(2, 0, 1))
            x = np.stack(x)
            z = s.run(None, {"yuz": x})[0] + s.run(None, {"yuz": x[:, :, :, ::-1].copy()})[0]  # canlıdaki gibi yüz ve aynası
            e = np.exp(z - z.max(1, keepdims=True))
            parca.append(e / e.sum(1, keepdims=True))
        sonuc[kume] = np.concatenate(parca)
        print(f"{ad} px={px} {kume}: doğruluk {accuracy_score(d.sinif, sonuc[kume].argmax(1)):.3f}", flush=True)
    ONBELLEK.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(yol, **sonuc)
    return sonuc


SECIM_BOYUT, EN_AZ_ARTIS = [None, 80, 64, 48], 0.002


def sec(adaylar: list[str], onceki: list[str]) -> None:
    k = kumeler()
    y = {"dogrulama": np.r_[k["dogrulama"].sinif.values, k["dogrulama_kdef"].sinif.values], "test": k["test"].sinif.values, "test_kdef": k["test_kdef"].sinif.values}
    boyutlar = [*SECIM_BOYUT, 32]
    p = {(m, px): olasilik(m, px, k) for m in set(adaylar) | set(onceki) for px in boyutlar}
    for v in p.values():
        v["dogrulama"] = np.r_[v["dogrulama"], v["dogrulama_kdef"]]

    def tahmin(grup: list[str], px, kume: str) -> np.ndarray:
        return np.mean([p[(m, px)][kume] for m in grup], axis=0).argmax(1)

    def olcut(grup: list[str]) -> float:
        return float(np.mean([f1_score(y["dogrulama"], tahmin(grup, px, "dogrulama"), average="macro") for px in SECIM_BOYUT]))

    tekler = sorted(adaylar, key=lambda m: -olcut([m]))
    grup, yol = [tekler[0]], [([tekler[0]], olcut([tekler[0]]))]
    while len(grup) < len(adaylar):
        aday = max(([*grup, m] for m in adaylar if m not in grup), key=olcut)
        if olcut(aday) - yol[-1][1] < EN_AZ_ARTIS:
            break
        grup = aday
        yol.append((grup, olcut(grup)))
    print("Seçim yolu:", [(" + ".join(g), round(s, 4)) for g, s in yol])
    print("Tek ağlar:", [(m, round(olcut([m]), 4)) for m in tekler])

    r, kisi = np.random.default_rng(0), k["test_kdef"].kisi.values
    satir = []
    for px in boyutlar:
        for ad, g in (("önceki", onceki), ("seçilen", grup)):
            satir.append({"Grup": ad, "Yüz (piksel)": px or "keskin", "Doğrulama doğruluk": accuracy_score(y["dogrulama"], tahmin(g, px, "dogrulama")),
                          "RAF-DB test": accuracy_score(y["test"], tahmin(g, px, "test")), "KDEF test": accuracy_score(y["test_kdef"], tahmin(g, px, "test_kdef"))})
        a, b = (tahmin(g, px, "test") == y["test"] for g in (grup, onceki))
        fr = [np.mean(a[i]) - np.mean(b[i]) for i in (r.integers(0, len(a), len(a)) for _ in range(2000))]
        a, b = (tahmin(g, px, "test_kdef") == y["test_kdef"] for g in (grup, onceki))
        u = np.unique(kisi)
        yer = {x: np.flatnonzero(kisi == x) for x in u}
        fk = []
        for _ in range(2000):
            i = np.concatenate([yer[x] for x in r.choice(u, len(u))])
            fk.append(np.mean(a[i]) - np.mean(b[i]))
        satir[-1] |= {"RAF-DB fark %95": f"{np.percentile(fr, 2.5):+.3f} / {np.percentile(fr, 97.5):+.3f}", "KDEF fark %95": f"{np.percentile(fk, 2.5):+.3f} / {np.percentile(fk, 97.5):+.3f}"}
    s = pd.DataFrame(satir).round(3)
    print("Seçilen:", " + ".join(grup), "\n", s.to_string(index=False))
    eski48 = s[(s.Grup == "önceki") & (s["Yüz (piksel)"] == 48)]["Doğrulama doğruluk"].iloc[0]
    yeni32 = s[(s.Grup == "seçilen") & (s["Yüz (piksel)"] == 32)]["Doğrulama doğruluk"].iloc[0]
    print(f"32 piksel: seçilen grup doğrulamada {yeni32:.3f}, önceki grup 48 pikselde {eski48:.3f} ->", "en küçük yüz 32'ye inebilir" if yeni32 >= eski48 else "48'de kalır")
    s.to_csv(KOK / "sonuclar" / "duygu" / "cozunurluk_secim.csv", index=False)
    o = {x: tahmin(grup, None, x) for x in y}  # keskin yüz, canlıdaki cv2 hattı: panel ve grafikler bu satırı gösterir
    pd.DataFrame({"Model": [" + ".join(grup)], "Ölçüt": [yol[-1][1]], "En küçük yüz": [32 if yeni32 >= eski48 else 48],
                  "Doğrulama F1": [f1_score(y["dogrulama"], o["dogrulama"], average="macro")], "Doğruluk": [accuracy_score(y["test"], o["test"])],
                  "F1 (macro)": [f1_score(y["test"], o["test"], average="macro")], "KDEF doğruluk": [accuracy_score(y["test_kdef"], o["test_kdef"])]}
                 ).round(4).to_csv(KOK / "sonuclar" / "duygu" / "cozunurluk_secilen.csv", index=False)
    np.savetxt(KOK / "sonuclar" / "duygu" / "hata_matrisi_secilen.csv", confusion_matrix(y["test"], o["test"]), fmt="%d", delimiter=",")


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--modeller", nargs="+", default=[], help="tek ağ ya da a+b+c biçiminde grup (olasılıklar ortalanır)")
    a.add_argument("--sec", nargs="+", help="aday ağlar: canlı grubu doğrulamayla yeniden seç")
    a.add_argument("--onceki", default="clip_vit_l_kdef+clip_vit_l_kdef_expw+clip_vit_kdef")
    a.add_argument("--boyutlar", nargs="+", type=int, default=[32, 48, 64, 80])
    a.add_argument("--kumeler", nargs="+", default=["dogrulama", "test", "dogrulama_kdef", "test_kdef"])
    a = a.parse_args()
    if a.sec:
        sec(a.sec, a.onceki.split("+"))
        return
    k = {x: d for x, d in kumeler().items() if x in a.kumeler}
    satir = []
    for grup in a.modeller:
        for px in [None, *a.boyutlar]:
            p = [olasilik(m, px, k) for m in grup.split("+")]
            for kume, d in k.items():
                o = np.mean([x[kume] for x in p], axis=0).argmax(1)
                satir.append({"Model": grup, "Yüz (piksel)": px or "keskin", "Küme": kume, "Doğruluk": accuracy_score(d.sinif, o), "F1 (macro)": f1_score(d.sinif, o, average="macro")})
    s = pd.DataFrame(satir).round(3)
    print(s.pivot_table(index=["Model", "Küme"], columns="Yüz (piksel)", values="Doğruluk", sort=False).to_string())
    s.to_csv(KOK / "sonuclar" / "duygu" / "cozunurluk.csv", index=False)


if __name__ == "__main__":
    main()

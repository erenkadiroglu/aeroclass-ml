"""sonuclar/ altındaki tablolardan sunum grafiklerini çizer. Yeni hesap yapmaz.

python grafikler.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

KOK = Path(__file__).resolve().parent / "sonuclar"
MAVI, TURUNCU, SOLUK = "#257de0", "#f47230", "#b9c0c8"
YAZI, IKINCIL, IZGARA = "#191919", "#666666", "#e6e6e6"
TON = LinearSegmentedColormap.from_list("mavi", ["#ffffff", "#9cc6f5", "#257de0", "#0d3f7d"])
DUYGULAR = ["şaşkın", "korkmuş", "iğrenmiş", "mutlu", "üzgün", "kızgın", "nötr"]
OZNITELIK = {
    "pitch_ort": "Baş eğimi", "esneme_sn_orani": "Esneme",
    "yaw_std": "Baş sağa-sola oynaması",
    "pitch_std": "Baş eğimi oynaması",
    "kirpma_enuzun_sn": "En uzun göz kapanması", "kirpma_ort_sn": "Ortalama kapanma süresi", "ear_std": "Göz açıklığı değişkenliği",
    "ear_p10": "En kapalı %10'luk düzey", "goz_kapali_ort": "Göz kapalılık skoru", "perclos": "Gözün kapalı olduğu süre (PERCLOS)",
    "ear_ort": "Ortalama göz açıklığı", "mar_ort": "Ortalama ağız açıklığı", "kirpma_dk": "Dakikadaki kırpma", "cene_ort": "Çene açıklığı",
}  # fmt: skip

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12, "text.color": YAZI, "axes.labelcolor": IKINCIL, "xtick.color": IKINCIL, "ytick.color": YAZI,
    "axes.edgecolor": IZGARA, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 15, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 14, "figure.facecolor": "white", "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.25,
})  # fmt: skip


def ozellik(k: str) -> str:
    ad = OZNITELIK[k.removesuffix("_fark")]
    return ad + ": normalden farkı" if k.endswith("_fark") else ad


def tr(x: float, n: int = 1) -> str:
    return f"{x:.{n}f}".replace(".", ",")


def kaydet(f, bolum: str, ad: str) -> None:
    (KOK / bolum).mkdir(exist_ok=True)
    f.savefig(KOK / bolum / f"{ad}.png")
    plt.close(f)
    print(f"{bolum}/{ad}.png")


def cubuk(bolum, ad, adlar, deger, baslik, eksen, secilen=(), sapma=None, cizgi=None, yazi=lambda v: tr(v, 2), sag=1.12):
    """Yatay çubuklar. Vurgulanan mavi, diğerleri soluk; değer çubuğun ucunda."""
    f, a = plt.subplots(figsize=(9, 0.52 * len(adlar) + 1.5))
    y = np.arange(len(adlar))[::-1]
    a.barh(y, deger, 0.56, color=[MAVI if n in secilen else SOLUK for n in adlar])
    if sapma is not None:
        a.errorbar(deger, y, xerr=sapma, fmt="none", ecolor=IKINCIL, elinewidth=1.3, capsize=3)
    for i, v in enumerate(deger):
        a.text(v + (sapma.iloc[i] if sapma is not None else 0) + max(deger) * 0.012, y[i], yazi(v), va="center", weight="bold" if adlar[i] in secilen else "normal")
    if cizgi:
        a.axvline(cizgi[0], color=IKINCIL, lw=1.5, ls=(0, (6, 4)))
        a.text(cizgi[0], len(adlar) - 0.35, cizgi[1], ha="center", va="bottom", color=IKINCIL, fontsize=10.5)
    a.set(yticks=y, yticklabels=adlar, xlim=(0, max(deger) * sag), xlabel=eksen)
    a.set_title(baslik, x=0, pad=30 if cizgi else 14)
    a.tick_params(length=0)
    a.xaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
    a.grid(axis="x", color=IZGARA, lw=0.8)
    a.set_axisbelow(True)
    a.spines["bottom"].set_visible(False)
    kaydet(f, bolum, ad)


def matris(bolum, ad, m, etiket, baslik):
    """Satır yüzdeleri: gerçek sınıfın yüzde kaçı nereye gitti."""
    o = 100 * m / m.sum(1, keepdims=True)
    b = 1.0 if len(m) > 3 else 1.5
    f, a = plt.subplots(figsize=(b * len(m) + 2.2, b * len(m) + 1.2))
    a.imshow(o, cmap=TON, vmin=0, vmax=100)
    for i in range(len(m)):
        for j in range(len(m)):
            a.text(j, i, f"%{o[i, j]:.0f}", ha="center", va="center", color="white" if o[i, j] > 45 else YAZI, weight="bold" if i == j else "normal")
    a.set(xticks=range(len(m)), yticks=range(len(m)), xticklabels=etiket, yticklabels=etiket, xlabel="Modelin tahmini", ylabel="Gerçek durum")
    a.set_xticks(np.arange(len(m) + 1) - 0.5, minor=True)
    a.set_yticks(np.arange(len(m) + 1) - 0.5, minor=True)
    a.grid(which="minor", color="white", lw=2)
    a.tick_params(which="both", length=0)
    if len(m) > 3:
        plt.setp(a.get_xticklabels(), rotation=35, ha="right")
    for s in a.spines.values():
        s.set_visible(False)
    a.set_title(baslik)
    kaydet(f, bolum, ad)


def tuzak(bolum, ad, deger, baslik, eksen, yazi):
    cubuk(bolum, ad, ["Doğru bölme", "Rastgele bölme (yanıltıcı)"], deger, baslik, eksen, secilen=("Doğru bölme",), yazi=yazi)


def kisi_sayisi() -> None:
    b = "kisi_sayisi"
    m = pd.read_csv(KOK / b / "modeller.csv")
    medyan = m.loc[m.Model.str.contains("medyan"), "Test MAE"].iloc[0]
    d = m[~m.Model.str.contains("öğrenmeyen")]
    cubuk(b, "1_modeller", d.Model.tolist(), d["Test MAE"].tolist(), "Sensörden kişi sayısı: ortalama hata", "Ortalama mutlak hata (kişi) · düşük olan iyi", ("SVR",), cizgi=(medyan, f"Hiç öğrenmeyen: {tr(medyan, 2)}"), sag=1.55)

    t = pd.read_csv(KOK / b / "test_tahminleri.csv")
    adlar = {1: "Derslik", 2: "Çalışma alanı 1", 3: "Çalışma alanı 2"}
    t["hata"] = (t.kisi - t.tahmin).abs()
    ders = t[t.oda == t.oda.min()]
    # Günler seçilmez: dersliğin en iyi, ortanca ve en kötü test günü yan yana gösterilir.
    h = ders.groupby("gun").hata.mean().sort_values()
    f, ek = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for a, (gun, ad) in zip(ek, [(h.index[0], "En iyi gün"), (h.index[len(h) // 2], "Ortanca gün"), (h.index[-1], "En kötü gün")], strict=True):
        g = ders[ders.gun == gun].sort_values("dk")
        a.plot(g.dk / 60, g.kisi, color=TURUNCU, lw=2, label="Kameranın saydığı")
        a.plot(g.dk / 60, g.tahmin.clip(lower=0), color=MAVI, lw=2, label="Sensörlerden tahmin")
        a.set_title(f"{ad} (hata {tr(h[gun])} kişi)", fontsize=12.5)
        a.set(xticks=range(0, 25, 6), xlim=(0, 24), xlabel="Saat (kayıttaki)")
        a.grid(axis="y", color=IZGARA, lw=0.8)
        a.tick_params(length=0)
    ek[0].set_ylabel("Kişi")
    f.legend(*ek[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(0.99, 1.06))
    f.suptitle(f"{adlar.get(ders.oda.iloc[0], 'Derslik')}: modelin hiç görmediği günler", x=0.01, y=1.04, ha="left", weight="bold", fontsize=15)
    f.tight_layout()
    kaydet(f, b, "2_test_gunleri")

    e = pd.read_csv(KOK / b / "deneyler.csv")
    x = e[e.Deney == "Bölme"].set_index("Durum").MAE
    tuzak(b, "3_bolme_tuzagi", [x["Gün bazlı"], x["Rastgele (yanıltıcı)"]], "Rastgele bölme hatayı olduğundan küçük gösterir", "Ortalama mutlak hata (kişi) · Random Forest", lambda v: tr(v, 2))


def yorgunluk() -> None:
    b = "yorgunluk"
    m = pd.read_csv(KOK / b / "modeller.csv")
    d = m[m.Model != "Hiç öğrenmeyen"]
    secilen = pd.read_csv(KOK / b / "secilen.csv").secilen[0]
    cubuk(b, "1_modeller", d.Model.tolist(), (100 * d["Doğruluk"]).tolist(), "Uyanık mı, uykulu mu? Hiç görülmemiş 48 kişi", "Doğruluk (%) · çizgiler: test grupları arasındaki sapma", (secilen,), sapma=100 * d["Katlar arası sapma"], cizgi=(50, "Şans: %50"), yazi=lambda v: "%" + tr(v), sag=1.25)
    i = m.index[m.Model == secilen][0]
    matris(b, "2_hata_matrisi", np.loadtxt(KOK / b / f"hata_matrisi_{i}.csv", delimiter=","), ["Uyanık", "Uykulu"], "Hangi durum karışıyor?")
    s = pd.read_csv(KOK / b / "oznitelik_onemi.csv", index_col=0).onem.head(8)
    cubuk(b, "3_oznitelikler", [ozellik(k) for k in s.index], (100 * s).tolist(), "Random Forest en çok neye bakıyor?", "Random Forest öznitelik önemi (%)", (ozellik(s.index[0]), ozellik(s.index[1])), yazi=lambda v: "%" + tr(v))
    p = pd.read_csv(KOK / b / "pca.csv")
    f, a = plt.subplots(figsize=(7.5, 5.6))
    p = p.sample(frac=1, random_state=0)
    a.scatter(p.pc1, p.pc2, s=16, c=np.where(p.durum == 0, MAVI, TURUNCU), alpha=0.6, lw=0)
    for ad, r in (("Uyanık", MAVI), ("Uykulu", TURUNCU)):
        a.scatter([], [], s=60, c=r, label=ad)
    lim = [np.percentile(p[c], q) for c in ("pc1", "pc2") for q in (0.5, 99.5)]
    disi = int(((p.pc1 < lim[0]) | (p.pc1 > lim[1]) | (p.pc2 < lim[2]) | (p.pc2 > lim[3])).sum())
    a.set(xlim=(lim[0] - 0.3, lim[1] + 0.3), ylim=(lim[2] - 0.3, lim[3] + 0.3), xlabel=f"1. temel bileşen ({disi} uç pencere çerçeve dışında)", ylabel="2. temel bileşen")
    a.grid(color=IZGARA, lw=0.8)
    a.set_axisbelow(True)
    a.tick_params(length=0)
    a.legend(frameon=False, loc="upper right", ncol=2, bbox_to_anchor=(1, 1.1))
    a.set_title("PCA: iki sınıf iç içe")
    kaydet(f, b, "4_pca")
    e = pd.read_csv(KOK / b / "deneyler.csv")
    tuzak(b, "5_bolme_tuzagi", [100 * e["Doğruluk"][0], 100 * e["Doğruluk"][1]], "Aynı kişi iki tarafta olunca sonuç şişer", "Doğruluk (%) · Random Forest, uyanık / uykulu", lambda v: "%" + tr(v))
    matris(b, "6_uc_sinif", np.loadtxt(KOK / b / "hata_matrisi_uc_sinif.csv", delimiter=","), ["Uyanık", "Az dikkatli", "Uykulu"], "Üç sınıf: ortadaki durum karışıyor")


def duygu() -> None:
    b = "duygu"
    if not (KOK / b / "derin.csv").exists():
        print("duygu: derin.csv yok, atlandı")
        return
    ad = {"cnn": "CNN (sıfırdan)", "vgg19": "VGG19", "resnet50": "ResNet50", "xception": "Xception", "convnext": "ConvNeXt", "efficientnet": "EfficientNetV2", "convnext_base": "ConvNeXt-Base", "swin": "Swin-B", "clip_vit": "CLIP ViT-B/16", "clip_vit_l": "CLIP ViT-L/14", "siglip_l": "SigLIP 2 ViT-L/16", "dfn_vit_l": "DFN CLIP ViT-L/14", "clip_vit_kdef": "CLIP ViT-B/16 + KDEF", "clip_vit_l_kdef": "CLIP ViT-L/14 + KDEF", "clip_vit_kdef_expw": "CLIP ViT-B/16 + KDEF + ExpW", "clip_vit_l_kdef_expw": "CLIP ViT-L/14 + KDEF + ExpW", "clip_vit_kdef_kucuk": "CLIP ViT-B/16 + KDEF, küçültme", "clip_vit_l_kdef_kucuk": "CLIP ViT-L/14 + KDEF, küçültme"}
    g, d = pd.read_csv(KOK / b / "geleneksel.csv"), pd.read_csv(KOK / b / "derin.csv")
    secilen, matris_adi = None, None
    for tablo, ek in (("cozunurluk_secilen.csv", "secilen"), ("birlestirme.csv", "birlesik")):  # canlıdaki grup: duygu/cozunurluk.py, yoksa birlestir.py
        if (KOK / b / tablo).exists():
            grup = pd.read_csv(KOK / b / tablo).sort_values("Ölçüt" if ek == "secilen" else "Doğrulama F1", ascending=False).iloc[:1]
            if " + " in grup.Model.iloc[0]:
                ad["birlesik"] = f"{grup.Model.iloc[0].count(' + ') + 1} ağın ortalaması"
                d, secilen, matris_adi = pd.concat([d, grup[d.columns.intersection(grup.columns)].assign(Model="birlesik")]), "birlesik", ek
                break
    d = d.reset_index(drop=True)
    secilen = secilen or d.loc[d["Doğrulama F1"].idxmax(), "Model"]  # seçim doğrulama kümesine göre, teste göre değil
    t = pd.concat([g[~g.Model.str.contains("öğrenmeyen")], d.assign(Model=d.Model.map(ad))])
    sans = 100 * g.loc[g.Model.str.contains("öğrenmeyen"), "Doğruluk"].iloc[0]
    cubuk(b, "1_modeller", t.Model.tolist(), (100 * t["Doğruluk"]).tolist(), "Yüz ifadesi: RAF-DB testinde 3.068 fotoğraf", "Doğruluk (%)", (ad[secilen],), cizgi=(sans, f"Hep 'mutlu' diyen: %{tr(sans)}"), yazi=lambda v: "%" + tr(v))
    cubuk(b, "2_modeller_f1", t.Model.tolist(), t["F1 (macro)"].tolist(), "Yüz ifadesi: her sınıfa eşit ağırlık", "Macro-F1", (ad[secilen],))
    matris(b, "3_hata_matrisi", np.loadtxt(KOK / b / f"hata_matrisi_{matris_adi or secilen}.csv", delimiter=","), DUYGULAR, ad[secilen])
    if (KOK / b / "kdef.csv").exists():  # poz verilmiş yüzler: RAF-DB ile eğitilen ağ ve KDEF eklenen seçim, sınıf sınıf
        k = pd.read_csv(KOK / b / "kdef.csv").set_index("Model")
        canli = grup.Model.iloc[0].replace(" + ", "+") if secilen == "birlesik" else secilen
        eski, yeni = k.loc["clip_vit_l"], k.loc[canli] if canli in k.index else k.iloc[-1]
        f, a = plt.subplots(figsize=(9, 5.2))
        y = np.arange(len(DUYGULAR))[::-1]
        a.barh(y + 0.19, 100 * eski[DUYGULAR], 0.36, color=SOLUK, label=f"Yalnız RAF-DB (%{tr(100 * eski['Doğruluk'])})")
        a.barh(y - 0.19, 100 * yeni[DUYGULAR], 0.36, color=MAVI, label=f"RAF-DB + KDEF (%{tr(100 * yeni['Doğruluk'])})")
        for i, d in enumerate(DUYGULAR):
            a.text(100 * eski[d] + 1, y[i] + 0.19, "%" + tr(100 * eski[d], 0), va="center", fontsize=10, color=IKINCIL)
            a.text(100 * yeni[d] + 1, y[i] - 0.19, "%" + tr(100 * yeni[d], 0), va="center", fontsize=10, weight="bold")
        a.set(yticks=y, yticklabels=[d[0].replace("i", "İ").upper() + d[1:] for d in DUYGULAR], xlim=(0, 112), xlabel="Doğru okunan (%)")
        a.set_title("Kameraya poz verilen yüzler: KDEF'in görülmemiş 20 kişisi", x=0, pad=34)
        a.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=10.5)
        a.tick_params(length=0)
        a.grid(axis="x", color=IZGARA, lw=0.8)
        a.set_axisbelow(True)
        a.spines["bottom"].set_visible(False)
        kaydet(f, b, "4_kdef_siniflar")
    if (KOK / b / "cozunurluk_secim.csv").exists():  # uzaktaki öğrenci: yüz küçüldükçe doğruluk (duygu/cozunurluk.py)
        c = pd.read_csv(KOK / b / "cozunurluk_secim.csv")
        boy = ["32", "48", "64", "80", "keskin"]
        f, a = plt.subplots(figsize=(8, 4.6))
        for grup_adi, r, yazi in (("önceki", SOLUK, "Önceki grup"), ("seçilen", MAVI, "Yeni grup (iki ağ küçültmeyle eğitildi)")):
            v = 100 * c[c.Grup == grup_adi].set_index(c[c.Grup == grup_adi]["Yüz (piksel)"].astype(str)).loc[boy, "RAF-DB test"]
            a.plot(range(len(boy)), v, color=r, lw=2.5, marker="o", ms=8, label=yazi)
            a.text(-0.12, v.iloc[0], "%" + tr(v.iloc[0]), color=YAZI if r == MAVI else IKINCIL, ha="right", va="center", fontsize=10)
        a.set(xticks=range(len(boy)), xticklabels=["32 px", "48 px", "64 px", "80 px", "Keskin"], xlim=(-0.6, 4.3), xlabel="Yüzün kameradaki genişliği", ylabel="RAF-DB test doğruluğu (%)")
        a.axvspan(0.75, 3.5, color=IZGARA, alpha=0.5, lw=0)
        a.text(2.1, a.get_ylim()[1] - 0.1, "Tapo C200, 2–5 m uzaklık", color=IKINCIL, ha="center", va="top", fontsize=10)
        a.legend(loc="lower right", frameon=False)
        a.grid(axis="y", color=IZGARA, lw=0.8)
        a.tick_params(length=0)
        a.set_title("Uzaktaki öğrenci: yüz küçüldükçe ifade doğruluğu")
        kaydet(f, b, "5_yuz_boyutu")
    if (KOK / b / "hata_matrisi_gruplar_raf.csv").exists():  # panelde gösterilen altı ifade, korkmuş şaşkınla birlikte (duygu/gruplar.py)
        sys.path.insert(0, str(KOK.parent / "canli"))
        from duygu_modeli import GRUP_ADLARI

        etiket = [g[0].replace("i", "İ").upper() + g[1:] for g in GRUP_ADLARI]
        matris(b, "6_gruplar", np.loadtxt(KOK / b / "hata_matrisi_gruplar_raf.csv", delimiter=","), etiket, "Paneldeki altı ifade (korkmuş, şaşkınla birlikte), RAF-DB testi")


def dikkat() -> None:
    b = "dikkat"
    m = pd.read_csv(KOK / b / "modeller.csv")
    d = m[m.Model != "Hiç öğrenmeyen"]
    secilen = pd.read_csv(KOK / b / "secilen.csv").secilen[0]
    cubuk(b, "1_modeller", d.Model.tolist(), d["Test ROC-AUC"].tolist(), "Dikkati dağınık mı? Hiç görülmemiş 21 kişi", "ROC-AUC · mavi: doğrulama kümesine göre seçilen model", (secilen,), cizgi=(0.5, "Şans: 0,50"), sag=1.25)
    matris(b, "2_hata_matrisi", np.loadtxt(KOK / b / "hata_matrisi.csv", delimiter=","), ["Odaklanmış", "Dağınık"], "Hangi durum karışıyor?")
    e = pd.read_csv(KOK / "yorgunluk" / "canli_esik.csv")
    e = e[e.Model == "Kişinin kendi normali"]
    f, a = plt.subplots(figsize=(8, 4.6))
    for s, r, ad in (("Yakalanan uykulu (RLDD)", MAVI, "Yakalanan uykulu"), ("Uykulu denen ilgili kişi (DAiSEE)", TURUNCU, "Yanlış alarm")):
        a.plot(e["Eşik"], 100 * e[s], color=r, lw=2, marker="o", ms=8)
        a.text(e["Eşik"].iloc[-1] + 0.008, 100 * e[s].iloc[-1], f"{ad} %{100 * e[s].iloc[-1]:.0f}", color=YAZI, va="center")
    a.set(xticks=e["Eşik"], xlim=(0.48, 0.92), ylim=(0, 80), xlabel="Yorgunluk eşiği (canlıda 0,65)", ylabel="Kişi / pencere (%)")
    a.xaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
    a.grid(axis="y", color=IZGARA, lw=0.8)
    a.tick_params(length=0)
    a.set_title("'Uykulu' eşiği neden 0,65?")
    kaydet(f, "yorgunluk", "7_canli_esik")


if __name__ == "__main__":
    kisi_sayisi()
    yorgunluk()
    duygu()
    dikkat()

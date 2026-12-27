"""Sıfırdan CNN ve transfer öğrenme (6. ve 7. hafta): VGG19, ResNet50, Xception; ek olarak ConvNeXt, EfficientNetV2, Swin, CLIP ViT (B/16, L/14),
DFN CLIP ViT-L/14 ve SigLIP 2 ViT-L/16.
GPU gerektirir (Kaggle).

    python duygu/derin.py --cikti /kaggle/working/duygu                                   # ilk altı ağ
    python duygu/derin.py --modeller clip_vit swin convnext_base --cikti /kaggle/working/b
    python duygu/derin.py --modeller clip_vit_l --epoch-ince 15 --cikti /kaggle/working/l   # T4'te yaklaşık 2 saat
    python duygu/derin.py --modeller clip_vit_l --kdef --epoch-ince 15 --cikti /kaggle/working/k   # RAF-DB + KDEF (duygu/kdef.py)
    python duygu/derin.py --modeller clip_vit_l --kdef --expw --epoch-bas 1 --epoch-ince 8 --cikti /kaggle/working/e   # + ExpW eğitimde

- Transfer iki aşamalıdır: önce yalnızca son katman, sonra tüm ağ düşük öğrenme oranıyla eğitilir.
- Büyük ağlarda (ConvNeXt-Base, Swin, ViT) alt katmanlar daha düşük hızla eğitilir (katman bazlı azalma): ön eğitimde öğrenilen
  genel görme bilgisi korunur. Her ağ kendi ön eğitimindeki renk ortalamasıyla beslenir.
- En iyi epoch doğrulama macro-F1'ine göre seçilir (early stopping). Test kümesine her model için bir kez bakılır.
- --kdef: eğitime KDEF'in 40 kişisi, doğrulamaya 10 kişisi eklenir; model adı "<ağ>_kdef" olur. En iyi epoch RAF-DB ve KDEF
  doğrulamasının birlikte macro-F1'ine göre seçilir. Test iki ayrı kümede raporlanır: RAF-DB testi ve KDEF'in 20 test kişisi.
- --expw: ExpW'den seçilen yüzler yalnızca eğitime eklenir (duygu/expw.py); model adına "_expw" eklenir.
- --kucuk: uzaktaki öğrenci. Eğitim fotoğraflarının yarısı, yüz canlıda 32–96 piksel genişliğinde görülmüş gibi küçültülüp
  geri büyütülür (duygu/cozunurluk.py ile aynı işlem). En iyi epoch, doğrulamanın keskin hâli ile 48 piksellik hâlinin
  (canlıdaki en küçük yüz) macro-F1 ortalamasıyla seçilir. Doğrulama ve test fotoğrafları aynıdır. Model adına "_kucuk" eklenir.
- Veri artırma yalnızca gerçek fotoğrafın çevrilmesi, hafif döndürülmesi, kırpılması, ışığının değişmesi ve küçültülmesidir.
  Görüntü üretme, MixUp ve SMOTE yoktur; dengesizlik sınıf ağırlığıyla ele alınır.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import timm.optim
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from veri import SINIFLAR, TOHUM, liste

ORT, SAPMA = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
AGLAR = {  # ad: (timm adı, girdi boyutu, batch[, ince ayar hızı, katman azalması])
    "cnn": (None, 100, 128),
    "vgg19": ("vgg19_bn.tv_in1k", 224, 64),
    "resnet50": ("resnet50.a1_in1k", 160, 64),
    "xception": ("legacy_xception.tf_in1k", 160, 64),
    "convnext": ("convnext_tiny.fb_in22k_ft_in1k", 224, 64),
    "efficientnet": ("tf_efficientnetv2_s.in21k_ft_in1k", 224, 64),
    "convnext_base": ("convnext_base.fb_in22k_ft_in1k", 224, 48, 1e-4, 0.8),
    "swin": ("swin_base_patch4_window7_224.ms_in22k_ft_in1k", 224, 48, 1e-4, 0.8),
    "clip_vit": ("vit_base_patch16_clip_224.openai", 224, 48, 3e-5, 0.7),
    "clip_vit_l": ("vit_large_patch14_clip_224.openai", 224, 32, 2e-5, 0.8),
    "dfn_vit_l": ("vit_large_patch14_clip_224.dfn2b", 224, 32, 2e-5, 0.8),
    "siglip_l": ("vit_large_patch16_siglip_256.v2_webli", 256, 32, 2e-5, 0.8),
}


class KucukCNN(nn.Module):
    """Dört evrişim bloğu + ortaklama + dropout + tam bağlı katman; ön eğitim yok."""

    def __init__(self, sinif: int = 7) -> None:
        super().__init__()
        blok, g = [], 3
        for c in (32, 64, 128, 256):
            blok += [nn.Conv2d(g, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(), nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.1)]
            g = c
        self.govde = nn.Sequential(*blok, nn.AdaptiveAvgPool2d(2), nn.Flatten())
        self.bas = nn.Sequential(nn.Linear(1024, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, sinif))

    def forward(self, x):
        return self.bas(self.govde(x))


YUZ_PIKSEL = 95  # 100×100 hizalı fotoğrafta yüz noktalarının genişliği (duygu/cozunurluk.py)


class Kucult:
    """Uzaktaki yüz: hizalı fotoğraf, yüz canlıda `px` piksel genişliğinde görülmüş gibi küçültülüp geri büyütülür."""

    def __init__(self, alt: float = 32, ust: float = 96, olasilik: float = 0.5, sabit: float | None = None) -> None:
        self.alt, self.ust, self.olasilik, self.sabit = alt, ust, olasilik, sabit

    def __call__(self, g: Image.Image) -> Image.Image:
        if self.sabit is None and random.random() >= self.olasilik:
            return g
        px = self.sabit or random.uniform(self.alt, self.ust)
        r = max(8, round(g.width * px / YUZ_PIKSEL))
        return g.resize((r, r), Image.BOX).resize(g.size, Image.BILINEAR) if r < g.width else g


class Yuzler(Dataset):
    def __init__(self, d: pd.DataFrame, boyut: int, egitim: bool, ort=ORT, sapma=SAPMA, kucult: Kucult | None = None) -> None:
        self.d = d.reset_index(drop=True)
        son, on = [T.ToTensor(), T.Normalize(ort, sapma)], [kucult] if kucult else []
        if egitim:
            self.t = T.Compose([*on, T.RandomResizedCrop(boyut, (0.8, 1.0), (0.9, 1.1)), T.RandomHorizontalFlip(), T.RandomRotation(12), T.ColorJitter(0.3, 0.3, 0.2), T.RandomGrayscale(0.1), *son])
        else:
            self.t = T.Compose([*on, T.Resize((boyut, boyut)), *son])

    def __len__(self) -> int:
        return len(self.d)

    def __getitem__(self, i: int):
        return self.t(Image.open(self.d.yol[i]).convert("RGB")), int(self.d.sinif[i])


def olc(y, p) -> dict:
    o = {"average": "macro", "zero_division": 0}
    return {"Kesinlik": precision_score(y, p, **o), "Hassasiyet": recall_score(y, p, **o), "Doğruluk": accuracy_score(y, p), "F1 (macro)": f1_score(y, p, **o)}


@torch.no_grad()
def tahmin(ag, yukleyici, cihaz) -> tuple[np.ndarray, np.ndarray]:
    ag.eval()
    y, o = [], []
    for x, e in yukleyici:
        with torch.autocast(cihaz.type, enabled=cihaz.type == "cuda"):
            o.append((ag(x.to(cihaz)) + ag(x.flip(3).to(cihaz))).softmax(1).float().cpu())
        y.append(e)
    return torch.cat(y).numpy(), torch.cat(o).numpy()


def egit(ag_adi: str, d: pd.DataFrame, a, cihaz) -> dict:
    torch.manual_seed(TOHUM)
    ad = ag_adi + ("_kdef" if a.kdef else "") + ("_expw" if a.expw else "") + ("_kucuk" if a.kucuk else "")
    timm_adi, boyut, batch, *ayar = AGLAR[ag_adi]
    hiz_ince, azalma = ayar if ayar else (a.hiz_ince, None)
    ag = (KucukCNN() if timm_adi is None else timm.create_model(timm_adi, pretrained=not a.deneme, num_classes=7, drop_rate=0.3)).to(cihaz)
    ort, sapma = (tuple(ag.pretrained_cfg["mean"]), tuple(ag.pretrained_cfg["std"])) if timm_adi else (ORT, SAPMA)
    parca = {"egitim": d[d.kume == "egitim"], "dogrulama": d[d.kume == "dogrulama"], "test": d[(d.kume == "test") & (d.kaynak == "raf")], "test_kdef": d[(d.kume == "test") & (d.kaynak == "kdef")]}
    yuk = {k: DataLoader(Yuzler(v, boyut, k == "egitim", ort, sapma, Kucult() if a.kucuk and k == "egitim" else None), batch, shuffle=k == "egitim", num_workers=a.isci, pin_memory=True, drop_last=k == "egitim") for k, v in parca.items() if len(v)}
    if a.kucuk:  # canlıdaki en küçük yüz (48 piksel)
        yuk["dogrulama_48"] = DataLoader(Yuzler(parca["dogrulama"], boyut, False, ort, sapma, Kucult(sabit=48)), batch, num_workers=a.isci, pin_memory=True)
    raf_dogrulama = (parca["dogrulama"].kaynak == "raf").values  # tahminler veri çerçevesi sırasıyla gelir
    say = d[d.kume == "egitim"].sinif.value_counts().sort_index().values
    agirlik = torch.tensor((say.sum() / (7 * say)) ** 0.5, dtype=torch.float32, device=cihaz)  # karekök: aşırı ağırlığı yumuşatır
    kayip = nn.CrossEntropyLoss(agirlik, label_smoothing=0.1)
    asamalar = [("sıfırdan", a.epoch_cnn, 1e-3, False)] if timm_adi is None else [("yalnızca son katman", a.epoch_bas, 1e-3, True), ("tüm ağ", a.epoch_ince, hiz_ince, False)]
    en_iyi, durum, gecmis, basla = -1.0, None, [], time.time()
    for asama, epoch, hiz, dondur in asamalar:
        if epoch == 0:
            continue
        if timm_adi:
            for p in ag.parameters():
                p.requires_grad = not dondur
            for p in ag.get_classifier().parameters():
                p.requires_grad = True
        if azalma and not dondur:
            opt = timm.optim.create_optimizer_v2(ag, "adamw", lr=hiz, weight_decay=0.05, layer_decay=azalma)
        else:
            opt = torch.optim.AdamW([p for p in ag.parameters() if p.requires_grad], lr=hiz, weight_decay=0.05)
        hizlar = [hiz * g.get("lr_scale", 1.0) for g in opt.param_groups]  # OneCycleLR timm'in katman ölçeğini kendisi uygulamaz
        plan = torch.optim.lr_scheduler.OneCycleLR(opt, hizlar, epochs=epoch, steps_per_epoch=len(yuk["egitim"]), pct_start=0.3)
        olcek, sabir = torch.amp.GradScaler(enabled=cihaz.type == "cuda"), 0
        for e in range(1, epoch + 1):
            ag.train()
            if dondur:  # donmuş gövdenin BatchNorm istatistikleri de değişmesin
                ag.eval()
                ag.get_classifier().train()
            top = 0.0
            for x, y in yuk["egitim"]:
                x, y = x.to(cihaz, non_blocking=True), y.to(cihaz, non_blocking=True)
                with torch.autocast(cihaz.type, enabled=cihaz.type == "cuda"):
                    k = kayip(ag(x), y)
                opt.zero_grad(set_to_none=True)
                olcek.scale(k).backward()
                olcek.step(opt)
                olcek.update()
                plan.step()
                top += k.item()
            y, o = tahmin(ag, yuk["dogrulama"], cihaz)
            f = f1_score(y, o.argmax(1), average="macro")
            if a.kucuk:
                y48, o48 = tahmin(ag, yuk["dogrulama_48"], cihaz)
                f = (f + f1_score(y48, o48.argmax(1), average="macro")) / 2
            gecmis.append({"asama": asama, "epoch": e, "egitim_kayip": top / len(yuk["egitim"]), "dogrulama_dogruluk": accuracy_score(y, o.argmax(1)), "dogrulama_f1": f})
            print(f"{ad:9s} {asama:20s} {e:2d}/{epoch}  kayıp {gecmis[-1]['egitim_kayip']:.3f}  doğrulama F1 {f:.3f}", flush=True)
            if f > en_iyi:
                en_iyi, durum, sabir = f, copy.deepcopy({k: v.cpu() for k, v in ag.state_dict().items()}), 0
            else:
                sabir += 1
                if sabir >= a.sabir:
                    break
    ag.load_state_dict(durum)
    y, o = tahmin(ag, yuk["test"], cihaz)
    _, od = tahmin(ag, yuk["dogrulama"], cihaz)
    ek = {}
    if "test_kdef" in yuk:
        yk, ok = tahmin(ag, yuk["test_kdef"], cihaz)
        ek = {"test_kdef": ok, "dogrulama_kdef": od[~raf_dogrulama]}
        np.savetxt(a.cikti / f"hata_matrisi_kdef_{ad}.csv", confusion_matrix(yk, ok.argmax(1), labels=range(7)), fmt="%d", delimiter=",")
    np.savez_compressed(a.cikti / f"olasilik_{ad}.npz", dogrulama=od[raf_dogrulama], test=o, **ek)  # model birleştirme için; "dogrulama" yalnız RAF-DB
    pd.DataFrame(gecmis).round(4).to_csv(a.cikti / f"gecmis_{ad}.csv", index=False)
    np.savetxt(a.cikti / f"hata_matrisi_{ad}.csv", confusion_matrix(y, o.argmax(1), labels=range(7)), fmt="%d", delimiter=",")
    ag.eval().float().cpu()
    torch.save(ag.state_dict(), a.cikti / f"duygu_{ad}.pt")
    try:
        torch.onnx.export(ag, torch.randn(1, 3, boyut, boyut), str(a.cikti / f"duygu_{ad}.onnx"), input_names=["yuz"], output_names=["skor"], dynamic_axes={"yuz": {0: "n"}, "skor": {0: "n"}}, opset_version=17, dynamo=False)
    except Exception as e:  # ağırlıklar .pt olarak zaten kayıtlı; sonuç kaybolmasın
        print("ONNX HATASI", ad, repr(e)[:300], flush=True)
    (a.cikti / f"duygu_{ad}.json").write_text(json.dumps({"siniflar": SINIFLAR, "boyut": boyut, "ortalama": ort, "sapma": sapma}, ensure_ascii=False))
    kdef_sonuc = {"KDEF doğruluk": accuracy_score(yk, ok.argmax(1)), "KDEF F1": f1_score(yk, ok.argmax(1), average="macro")} if ek else {}
    return {"Model": ad, "Doğrulama F1": en_iyi, **olc(y, o.argmax(1)), **kdef_sonuc, "Parametre (M)": sum(p.numel() for p in ag.parameters()) / 1e6, "Süre (dk)": (time.time() - basla) / 60}


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--modeller", nargs="+", default=list(AGLAR)[:6], choices=list(AGLAR))
    a.add_argument("--cikti", type=Path, required=True)
    a.add_argument("--epoch-cnn", type=int, default=60)
    a.add_argument("--epoch-bas", type=int, default=3)
    a.add_argument("--epoch-ince", type=int, default=20)
    a.add_argument("--hiz-ince", type=float, default=1e-4)
    a.add_argument("--sabir", type=int, default=8)
    a.add_argument("--isci", type=int, default=4)
    a.add_argument("--deneme", action="store_true", help="kod sınaması: 40'ar görüntü, 1 epoch, ön eğitim yok")
    a.add_argument("--kdef", action="store_true", help="KDEF'i eğitime ve doğrulamaya ekle, ayrıca test et (duygu/kdef.py)")
    a.add_argument("--expw", action="store_true", help="ExpW'yi yalnızca eğitime ekle (önce duygu/expw.py ile hazırlanmalı)")
    a.add_argument("--kucuk", action="store_true", help="uzaktaki yüzler için eğitim fotoğraflarını küçült; seçimde 48 piksellik doğrulama da sayılır")
    a = a.parse_args()
    a.cikti.mkdir(parents=True, exist_ok=True)
    d = liste().assign(kaynak="raf")
    if a.kdef:
        from kdef import liste as kdef_liste

        d = pd.concat([d, kdef_liste().drop(columns="kisi").assign(kaynak="kdef")], ignore_index=True)
    if a.expw:
        from expw import liste as expw_liste

        e = expw_liste()
        assert len(e), "ExpW hazır değil: önce duygu/expw.py"
        d = pd.concat([d, e.assign(kaynak="expw")], ignore_index=True)
    if a.deneme:
        d = d.groupby(["kaynak", "kume", "sinif"]).head(6)
        a.epoch_cnn = a.epoch_bas = a.epoch_ince = 1
        for k, (n, b, _, *ayar) in list(AGLAR.items()):
            AGLAR[k] = (n, b, 8, *ayar)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Cihaz:", cihaz, "|", d.kume.value_counts().to_dict(), flush=True)
    sonuc = []
    for ad in a.modeller:
        sonuc.append(egit(ad, d, a, cihaz))
        pd.DataFrame(sonuc).round(3).to_csv(a.cikti / "derin.csv", index=False)  # her modelden sonra: oturum düşerse kaybolmasın
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in sonuc[-1].items()}, flush=True)


if __name__ == "__main__":
    main()

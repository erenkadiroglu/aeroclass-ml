"""Elenen aday: gerçek sınıf videolarından davranış etiketleri (öne bakma, baş çevirme, cihaz, uyuma...).

    python dikkat/sinif_denemesi.py --zip veri/dikkat/sinif.zip --agirlik resnet50.pth

11 video yalnızca 3 farklı öğrenci grubundan oluşur. ImageNet ResNet50 öznitelikleri + lojistik regresyon/SVM, bir grup tamamen
dışarıda bırakılarak ölçülür; rastgele bölmeyle arasındaki fark, modelin davranışı değil kişileri tanıdığını gösterir.
"""

from __future__ import annotations

import argparse
import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DAVRANIS = ["handrise", "look_forward", "read", "sleep", "stand", "turn_head", "using_device", "write"]
DURUM = {"look_forward": 0, "read": 0, "write": 0, "turn_head": 1, "using_device": 1, "sleep": 2}  # odaklanmış, dağınık, uykulu


def kirpmalar(yol: Path) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    z, x, y, g = zipfile.ZipFile(yol), [], [], []
    for n in sorted(a for a in z.namelist() if a.endswith(".jpg")):
        video = re.sub(r"[-_]?\d+_jpg.*", "", n.split("/")[-1])
        if "seminar" in video:  # boş salonda tek kişi
            continue
        grup = "A" if video.startswith("owais") else "C" if "zaeem" in video or video.startswith("1-") else "B"
        kare = Image.open(io.BytesIO(z.read(n))).convert("RGB")
        G, Y = kare.size
        for satir in z.read(n.replace("images/", "labels/").replace(".jpg", ".txt")).decode().split("\n"):
            s = satir.split()
            if len(s) != 5 or DAVRANIS[int(s[0])] not in DURUM:
                continue
            a, b, w, h = (float(q) * k for q, k in zip(s[1:], (G, Y, G, Y), strict=True))
            r = max(w, h) * 0.55
            x.append(np.asarray(kare.crop((int(a - r), int(b - r), int(a + r), int(b + r))).resize((224, 224), Image.BICUBIC)))
            y.append(DURUM[DAVRANIS[int(s[0])]])
            g.append(grup)
    return torch.from_numpy(np.stack(x)).permute(0, 3, 1, 2), np.array(y), np.array(g)


@torch.inference_mode()
def oznitelik(x: torch.Tensor, agirlik: Path | None) -> np.ndarray:
    ag = timm.create_model("resnet50", pretrained=agirlik is None)
    if agirlik:
        ag.load_state_dict(torch.load(agirlik, weights_only=True))
    ag.reset_classifier(0)
    ag.eval()
    ort, sapma = (torch.tensor(v)[:, None, None] for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
    return np.concatenate([ag((p.float() / 255 - ort) / sapma).numpy() for p in x.split(32)])


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--zip", type=Path, required=True)
    a.add_argument("--agirlik", type=Path)
    a = a.parse_args()
    x, y, g = kirpmalar(a.zip)
    X, satir = oznitelik(x, a.agirlik), []
    for ad, m in {
        "Hiç öğrenmeyen": DummyClassifier(strategy="prior"),
        "Lojistik regresyon": make_pipeline(StandardScaler(), LogisticRegression(C=0.01, class_weight="balanced", max_iter=500)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(class_weight="balanced")),
    }.items():
        p = cross_val_predict(m, X, y, groups=g, cv=LeaveOneGroupOut(), n_jobs=3)
        r = cross_val_predict(m, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), n_jobs=3)
        satir.append({"Model": ad, "Görülmemiş grup: dengeli doğruluk": balanced_accuracy_score(y, p), "Görülmemiş grup: F1": f1_score(y, p, average="macro"), "Rastgele bölme: F1": f1_score(y, r, average="macro")})
    s = pd.DataFrame(satir).round(3)
    print(len(y), "kırpma\n", s.to_string(index=False))
    s.to_csv(Path(__file__).resolve().parents[1] / "sonuclar" / "dikkat" / "elenen_sinif_verisi.csv", index=False)


if __name__ == "__main__":
    main()

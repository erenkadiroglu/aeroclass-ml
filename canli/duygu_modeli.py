"""Eğitilmiş duygu modelini yükler: CNN/transfer (.onnx) ya da HOG+SVM (.joblib)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parents[1]
SINIFLAR = ["şaşkın", "korkmuş", "iğrenmiş", "mutlu", "üzgün", "kızgın", "nötr"]


class DuyguModeli:
    def __init__(self, yol: Path) -> None:
        self.ad = yol.stem
        if yol.suffix == ".onnx":
            import onnxruntime as ort

            b = json.loads(yol.with_suffix(".json").read_text(encoding="utf-8"))
            assert b["siniflar"] == SINIFLAR, "sınıf sırası farklı"
            self.boyut, self.ort, self.sapma = b["boyut"], np.float32(b["ortalama"]), np.float32(b["sapma"])
            var = [s for s in ("CUDAExecutionProvider", "CPUExecutionProvider") if s in ort.get_available_providers()]
            self.oturum, self.svm = ort.InferenceSession(str(yol), providers=var), None
        else:
            import joblib

            sys.path.insert(0, str(KOK / "duygu"))
            self.svm, self.boyut = joblib.load(yol), 100

    def olasilik(self, yuz_bgr: np.ndarray) -> np.ndarray:
        """100×100 hizalı yüz → 7 olasılık. SVM olasılık vermez; tahmin edilen sınıfa 1 yazılır."""
        if self.svm is not None:
            from geleneksel import hog_ozellik

            return np.eye(7)[int(self.svm.predict(hog_ozellik(cv2.cvtColor(yuz_bgr, cv2.COLOR_BGR2GRAY))[None])[0])]
        g = cv2.cvtColor(cv2.resize(yuz_bgr, (self.boyut, self.boyut), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        x = ((g.astype(np.float32) / 255 - self.ort) / self.sapma).transpose(2, 0, 1)
        x = np.stack([x, x[:, :, ::-1]]).astype(np.float32)  # eğitimdeki test gibi: yüz ve aynası birlikte okunur
        s = self.oturum.run(None, {"yuz": x})[0].mean(0)
        s = np.exp(s - s.max())
        return s / s.sum()


def varsayilan() -> Path:
    """Doğrulama kümesindeki sıraya göre eldeki en iyi model."""
    for ad in ("vgg19.onnx", "xception.onnx", "cnn.onnx"):
        if (yol := KOK / "modeller" / f"duygu_{ad}").exists():
            return yol
    return KOK / "modeller" / "duygu_hog_svm.joblib"

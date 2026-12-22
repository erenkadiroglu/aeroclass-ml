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
            self.oturum, self.svm = ort.InferenceSession(str(yol)), None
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
        x = ((g.astype(np.float32) / 255 - self.ort) / self.sapma).transpose(2, 0, 1)[None]
        s = self.oturum.run(None, {"yuz": x.astype(np.float32)})[0][0]
        s = np.exp(s - s.max())
        return s / s.sum()


def varsayilan() -> Path:
    onnx = sorted((KOK / "modeller").glob("duygu_*.onnx"))
    return onnx[0] if onnx else KOK / "modeller" / "duygu_hog_svm.joblib"

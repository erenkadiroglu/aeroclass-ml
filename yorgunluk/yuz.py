"""Tek kareden yüz ölçümleri: göz açıklığı (EAR), ağız açıklığı (MAR), baş açısı. MediaPipe Face Landmarker, 478 nokta.

Eğitim verisini çıkaran kod da canlı kamera da bu dosyayı kullanır; böylece iki tarafta aynı ölçüm yapılır.
"""

from __future__ import annotations

import math
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODEL_ADRESI = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
SAG_GOZ = (33, 160, 158, 133, 153, 144)
SOL_GOZ = (362, 385, 387, 263, 373, 380)
AGIZ = (78, 13, 308, 14)  # sol köşe, üst iç dudak, sağ köşe, alt iç dudak
SUTUNLAR = ["t", "yuz", "ear", "mar", "yaw", "pitch", "roll", "goz_kapali", "cene_acik", "yuz_px"]


def model_yolu(klasor: Path) -> Path:
    yol = klasor / "face_landmarker.task"
    if not yol.exists():
        klasor.mkdir(parents=True, exist_ok=True)
        gecici = yol.with_suffix(".indiriliyor")
        urllib.request.urlretrieve(MODEL_ADRESI, gecici)
        gecici.rename(yol)
    return yol


def _ear(n: np.ndarray, i: tuple[int, ...]) -> float:
    u = np.linalg.norm
    return float((u(n[i[1]] - n[i[5]]) + u(n[i[2]] - n[i[4]])) / (2 * u(n[i[0]] - n[i[3]]) + 1e-6))


class YuzOlcer:
    def __init__(self, model: Path, video: bool = True) -> None:
        self.video = video
        self.ham: list[float] | None = None  # son karenin baş açıları + 52 yüz kası skoru (dikkat modeli kullanır)
        self._d = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model)),
                running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
                num_faces=1,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
        )

    def kapat(self) -> None:
        self._d.close()

    def olc(self, bgr: np.ndarray, t: float) -> tuple[list[float], np.ndarray | None]:
        """(SUTUNLAR sırasında ölçümler, piksel cinsinden 478 nokta). Yüz yoksa ölçümler NaN."""
        g = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        s = self._d.detect_for_video(g, int(t * 1000)) if self.video else self._d.detect(g)
        self.ham = None
        if not s.face_landmarks:
            return [t, 0] + [math.nan] * 8, None
        y, x = bgr.shape[:2]
        n = np.array([(p.x * x, p.y * y) for p in s.face_landmarks[0]], dtype=np.float32)
        b = {c.category_name: c.score for c in s.face_blendshapes[0]}
        r = np.asarray(s.facial_transformation_matrixes[0])[:3, :3]
        yaw = math.degrees(math.atan2(-r[2, 0], math.hypot(r[0, 0], r[1, 0])))
        pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
        roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
        self.ham = [yaw, pitch, roll, *(c.score for c in s.face_blendshapes[0])]
        a = np.linalg.norm
        mar = float(a(n[AGIZ[1]] - n[AGIZ[3]]) / (a(n[AGIZ[0]] - n[AGIZ[2]]) + 1e-6))
        kapali = (b.get("eyeBlinkLeft", 0.0) + b.get("eyeBlinkRight", 0.0)) / 2
        px = float(min(np.ptp(n[:, 0]), np.ptp(n[:, 1])))
        return [t, 1, (_ear(n, SAG_GOZ) + _ear(n, SOL_GOZ)) / 2, mar, yaw, pitch, roll, kapali, b.get("jawOpen", 0.0), px], n

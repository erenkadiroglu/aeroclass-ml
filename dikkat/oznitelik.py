"""10 saniyelik pencereden dikkat öznitelikleri. Eğitim ve canlı kamera aynı fonksiyonu kullanır.

Girdi, YuzOlcer.ham satırlarıdır: baş açıları (yaw, pitch, roll) ve 52 yüz kası skoru; bakış yönü de bu skorlardan gelir.
Yüzün kadrajdaki yeri, kameraya uzaklığı ve başın/bakışın mutlak açısı bilerek kullanılmaz: bunlar dikkati değil, kameranın
konumunu anlatır. Açıların yalnızca pencere içindeki değişimi kullanılır (dikkat/deneyler.py: başarı düşmüyor).
"""

from __future__ import annotations

import numpy as np

PENCERE_SN = 10
HIZ = 6  # saniyede ölçüm
EN_AZ_YUZ = 0.6
HAM = 55
# MediaPipe yüz kası sırası (0: _neutral). Göz bakışı: 11-12 aşağı, 13-14 içe, 15-16 dışa, 17-18 yukarı; sol göz önce.
KAS = [
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight", "mouthFunnel", "mouthLeft", "mouthLowerDownLeft",
    "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower",
    "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight",
]  # fmt: skip
ANA = ["yaw", "pitch", "roll", "bakis_yatay", "bakis_asagi", "bakis_yukari", "goz_kapali"]
YUZ = [k[:-4] for k in KAS if k.endswith("Left") and k not in ("jawLeft", "mouthLeft") and not k.startswith(("eyeLook", "eyeBlink"))]
TEK = ["browInnerUp", "jawOpen", "mouthClose", "mouthFunnel", "mouthPucker", "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper"]
ADLAR = [
    "yuz_orani", "bas_yana_orani", "bas_asagi_orani", "goz_kapali_ort", "goz_kapali_p10", "goz_kapali_p90",
    *[f"{a}_{o}" for o in ("std", "hareket") for a in ANA],
    *[f"{k}_{o}" for o in ("ort", "std") for k in (*YUZ, *TEK)],
]  # fmt: skip


def pencere_oznitelik(ham: np.ndarray) -> np.ndarray | None:
    """ham: (kare, 55); yüz bulunamayan kare NaN satırıdır."""
    ham = np.asarray(ham, dtype=np.float64).reshape(-1, HAM)
    var = np.isfinite(ham[:, 0])
    if len(ham) < 20 or var.mean() < EN_AZ_YUZ:
        return None
    aci, k = ham[var, :3], {ad: ham[var, 3 + i] for i, ad in enumerate(KAS)}
    ana = np.column_stack([
        aci,
        (k["eyeLookInLeft"] + k["eyeLookOutRight"] - k["eyeLookInRight"] - k["eyeLookOutLeft"]) / 2,
        (k["eyeLookDownLeft"] + k["eyeLookDownRight"]) / 2,
        (k["eyeLookUpLeft"] + k["eyeLookUpRight"]) / 2,
        (k["eyeBlinkLeft"] + k["eyeBlinkRight"]) / 2,
    ])  # fmt: skip
    yuz = np.column_stack([*[(k[a + "Left"] + k[a + "Right"]) / 2 for a in YUZ], *[k[a] for a in TEK]])
    sapma = aci - np.median(aci, axis=0)
    return np.concatenate([
        [var.mean(), (np.abs(sapma[:, 0]) > 12).mean(), (np.abs(sapma[:, 1]) > 10).mean()],
        [ana[:, 6].mean(), *np.percentile(ana[:, 6], [10, 90])],
        ana.std(0), np.abs(np.diff(ana, axis=0)).mean(0),
        yuz.mean(0), yuz.std(0),
    ])  # fmt: skip

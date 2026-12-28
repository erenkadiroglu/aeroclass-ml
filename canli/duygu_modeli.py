"""Eğitilmiş duygu modelini yükler: CNN/transfer (.onnx) ya da HOG+SVM (.joblib)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parents[1]
SINIFLAR = ["şaşkın", "korkmuş", "iğrenmiş", "mutlu", "üzgün", "kızgın", "nötr"]
# Panelde gösterilen altı ifade. Model yedi ifadeyle eğitilir ve ölçülür (RAF-DB, KDEF); korkmuş, şaşkınla birlikte gösterilir:
# sınıfta korkuya nadiren rastlanır ve iki ifade yüzde en çok karışan çifttir (kaşlar kalkar, gözler açılır).
# Bu birleştirme sonuçlara bakmadan belirlendi; bir satırın olasılığı üyelerinin olasılıkları toplamıdır.
GRUPLAR = {"mutlu": ["mutlu"], "nötr": ["nötr"], "şaşkın": ["şaşkın", "korkmuş"], "üzgün": ["üzgün"], "kızgın": ["kızgın"], "iğrenmiş": ["iğrenmiş"]}
GRUP_ADLARI = list(GRUPLAR)
GRUP_MATRISI = np.array([[s in GRUPLAR[g] for s in SINIFLAR] for g in GRUP_ADLARI], dtype=np.float32)  # 6×7


def grupla(olasilik: np.ndarray) -> np.ndarray:
    """Yedi ifade olasılığı (son eksen) → paneldeki altı ifadenin olasılığı."""
    return olasilik @ GRUP_MATRISI.T


def yarim_duyarlik(yol: Path) -> Path:
    """Modelin FP16 kopyası: ilk çalıştırmada bir kez yazılır. Girdi ve çıktı FP32 kalır. RAF-DB ve KDEF'ten 1.600 test
    fotoğrafında FP32 ile aynı sınıfı verdi, olasılık farkı en çok 0,08."""
    yeni = yol.with_name(yol.stem + "_fp16.onnx")
    if not yeni.exists() or yeni.stat().st_mtime < yol.stat().st_mtime:
        import onnx
        from onnxruntime.transformers.float16 import convert_float_to_float16

        print(f"{yol.name} yarım duyarlığa çevriliyor (bir kez, yaklaşık 1 dakika)...", flush=True)
        gecici = yeni.with_suffix(".yaziliyor")
        onnx.save(convert_float_to_float16(onnx.load(str(yol)), keep_io_types=True), str(gecici))
        gecici.replace(yeni)
    return yeni


class DuyguModeli:
    def __init__(self, yol: Path) -> None:
        self.ad = yol.stem
        if yol.suffix == ".onnx":
            import onnxruntime as ort

            b = json.loads(yol.with_suffix(".json").read_text(encoding="utf-8"))
            assert b["siniflar"] == SINIFLAR, "sınıf sırası farklı"
            self.boyut, self.ort, self.sapma = b["boyut"], np.float32(b["ortalama"]), np.float32(b["sapma"])
            var = [s for s in ("CUDAExecutionProvider", "CPUExecutionProvider") if s in ort.get_available_providers()]
            if "CUDAExecutionProvider" in var:  # ekran kartında yarım duyarlık yaklaşık iki kat hızlı; işlemcide değil
                yol = yarim_duyarlik(yol)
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


class Birlesik:
    """Birden çok modelin olasılıklarının ortalaması (duygu/birlestir.py)."""

    def __init__(self, yollar: list[Path]) -> None:
        self.modeller = [DuyguModeli(y) for y in yollar]
        self.ad = " + ".join(m.ad.removeprefix("duygu_") for m in self.modeller)

    def olasilik(self, yuz_bgr: np.ndarray) -> np.ndarray:
        return np.mean([m.olasilik(yuz_bgr) for m in self.modeller], axis=0)


def varsayilan() -> list[Path]:
    """Dosyaları bu bilgisayarda bulunan en iyi model ya da model grubu. Önce, keskin ve 80/64/48 piksellik yüzlerin doğrulamasıyla
    seçilen grup (cozunurluk_secilen.csv, duygu/cozunurluk.py); dosyaları yoksa keskin doğrulamadaki sıra (birlestirme.csv), o da yoksa
    eldeki en iyi tek ağ (derin.csv; ör. 6 MB'lık CNN)."""
    for tablo, olcut in (("cozunurluk_secilen.csv", "Ölçüt"), ("birlestirme.csv", "Doğrulama F1"), ("derin.csv", "Doğrulama F1")):
        yol = KOK / "sonuclar" / "duygu" / tablo
        if not yol.exists():
            continue
        with yol.open(encoding="utf-8") as f:
            for s in sorted(csv.DictReader(f), key=lambda s: -float(s[olcut])):
                yollar = [KOK / "modeller" / f"duygu_{ad}.onnx" for ad in s["Model"].split(" + ")]
                if all(y.exists() for y in yollar):
                    return yollar
    return [KOK / "modeller" / "duygu_hog_svm.joblib"]

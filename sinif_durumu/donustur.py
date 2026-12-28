"""Hüseyin'in `aeroclass_modeller.joblib` dosyasını `modeller/sinif_durumu.npz` biçimine çevirir ve ikisinin aynı sonucu
verdiğini denetler. Kaynak dosyanın kaydedildiği scikit-learn sürümüyle çalıştırılır:

    pip install scikit-learn==1.9.1
    python sinif_durumu/donustur.py aeroclass_modeller.joblib

`.joblib` açılırken kod çalıştırabilir; bu yüzden yalnızca beklenen sınıflara izin verilir.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from joblib import numpy_pickle
from sinif_model import MODEL_YOLU, Modeller

IZINLI = ("sklearn.ensemble._forest", "sklearn.tree._classes", "sklearn.tree._tree", "sklearn.preprocessing._data", "sklearn.svm._classes", "sklearn.cluster._kmeans", "numpy", "numpy._core.multiarray", "joblib.numpy_pickle")


class _Guvenli(numpy_pickle.NumpyUnpickler):
    def find_class(self, modul, ad):
        if modul not in IZINLI:
            raise ValueError(f"Model dosyasında beklenmeyen içerik: {modul}.{ad}")
        return super().find_class(modul, ad)


def guvenli_yukle(yol: str | Path) -> dict:
    asil, numpy_pickle.NumpyUnpickler = numpy_pickle.NumpyUnpickler, _Guvenli
    try:
        return numpy_pickle.load(yol)
    finally:
        numpy_pickle.NumpyUnpickler = asil


def diziler(m: dict) -> dict[str, np.ndarray]:
    """scikit-learn modellerini düz dizilere açar (egit.py de bunu kullanır)."""
    k, kok, parca = m["klima"]["model"], [], {a: [] for a in ("sol", "sag", "oznitelik", "esik", "acik")}
    n = 0
    for a in k.estimators_:
        t = a.tree_
        kok.append(n)
        for ad, v in [("sol", t.children_left), ("sag", t.children_right)]:
            parca[ad].append(np.where(v >= 0, v + n, -1))
        parca["oznitelik"].append(t.feature)
        parca["esik"].append(t.threshold)
        v = t.value[:, 0, :]
        parca["acik"].append(v[:, 1] / v.sum(1))
        n += t.node_count
    tur = {"sol": np.int32, "sag": np.int32, "oznitelik": np.int8, "esik": np.float64, "acik": np.float64}
    d = {f"klima_{a}": np.concatenate(v).astype(tur[a]) for a, v in parca.items()} | {"klima_kok": np.array(kok, np.int32)}
    for yeni, eski in [("ders", "ders"), ("dersdisi", "ders_disi")]:
        z, s = m["ariza"][eski]["olcek"], m["ariza"][eski]["model"]
        d |= {f"{yeni}_ort": z.mean_, f"{yeni}_olcek": z.scale_, f"{yeni}_vektor": s.support_vectors_, f"{yeni}_agirlik": s.dual_coef_[0], f"{yeni}_sabit": s.intercept_[0], f"{yeni}_gama": np.float64(s._gamma)}
    q = m["kume"]
    d |= {"kume_ort": q["olcek"].mean_, "kume_olcek": q["olcek"].scale_, "kume_merkez": q["model"].cluster_centers_}
    bilgi = {"surum": m["surum"], "klima_oznitelik": list(m["klima"]["oznitelik"]), "kume_oznitelik": list(q["oznitelik"]), "kume_ad": [q["ad"][i] for i in range(len(q["ad"]))], "sicrama_C": m["ariza"]["sicrama_C"]}
    return d | {"bilgi": np.array(json.dumps(bilgi, ensure_ascii=False))}


def yaz(m: dict, yol: Path = MODEL_YOLU) -> None:
    yol.parent.mkdir(exist_ok=True)
    np.savez_compressed(yol, **diziler(m))


def denetle(m: dict, yeni: Modeller, n: int = 20_000) -> dict[str, float]:
    """Öznitelik uzayının her yerinden rastgele noktalarda iki uygulamanın farkı. Yalnızca eşitlik sınamasıdır, eğitim verisi değil."""
    r = np.random.default_rng(0)
    alt, ust = np.array([10, 15, -5, 10, -15, -4, -15, -5, -20, -6, -25, 0, 8.0]), np.array([33, 90, 40, 100, 30, 4, 15, 5, 20, 6, 25, 35, 18.0])
    x = r.uniform(alt, ust, (n, 13))
    s = {"klima_fark": float(np.abs(m["klima"]["model"].predict_proba(x)[:, 1] - yeni.klima_olasilik(x)).max())}
    for ders, ad in [(True, "ders"), (False, "ders_disi")]:
        q = m["ariza"][ad]
        x = q["olcek"].mean_ + r.normal(0, 3, (n, 3)) * q["olcek"].scale_
        s[f"ariza_{ad}_ayri"] = float((yeni.ariza_supheli(x, ders) != (q["model"].predict(q["olcek"].transform(x)) == -1)).sum())
    q = m["kume"]
    x = q["olcek"].mean_ + r.normal(0, 3, (n, 5)) * q["olcek"].scale_
    s["kume_ayri"] = float((yeni.kume(x) != q["model"].predict(q["olcek"].transform(x))).sum())
    return s


if __name__ == "__main__":
    m = guvenli_yukle(sys.argv[1])
    yaz(m)
    s = denetle(m, Modeller())
    print("Eşitlik (20.000 nokta):", s)
    if s["klima_fark"] > 1e-9 or any(v for k, v in s.items() if k.endswith("ayri")):
        raise SystemExit("Dönüştürülen model aynı sonucu vermiyor.")
    print(f"{MODEL_YOLU} yazıldı ({MODEL_YOLU.stat().st_size / 1e6:.1f} MB)")

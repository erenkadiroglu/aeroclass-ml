"""Dış hava: Open-Meteo'nun güncel sıcaklık ve nemi (anahtar gerekmez, veri CC BY 4.0, https://open-meteo.com).

Sınıfta dış hava sensörü yok; klima modeli ise dış sıcaklığı ve nemi ister. Konum bir ondalığa yuvarlanarak (yaklaşık
10 km) gönderilir; başka hiçbir bilgi gitmez.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request

ADRES = "https://api.open-meteo.com/v1/forecast"


def konum_oku(metin: str) -> tuple[float, float] | None:
    """ "37.6,36.9" → (37.6, 36.9). Boşsa None."""
    if not metin.strip():
        return None
    try:
        enlem, boylam = (round(float(x), 1) for x in metin.split(","))
    except ValueError:
        raise SystemExit(f"SINIF_KONUM 'enlem,boylam' biçiminde olmalı (ör. 37.6,36.9), okunan: {metin!r}") from None
    if not (-90 <= enlem <= 90 and -180 <= boylam <= 180):
        raise SystemExit(f"SINIF_KONUM dünya üzerinde bir yer değil: {metin!r}")
    return enlem, boylam


def dis_hava(konum: tuple[float, float], sure: float = 10) -> tuple[float, float]:
    """(sıcaklık °C, bağıl nem %)"""
    s = urllib.parse.urlencode({"latitude": konum[0], "longitude": konum[1], "current": "temperature_2m,relative_humidity_2m"})
    with urllib.request.urlopen(f"{ADRES}?{s}", timeout=sure) as y:
        g = json.load(y)["current"]
    return float(g["temperature_2m"]), float(g["relative_humidity_2m"])

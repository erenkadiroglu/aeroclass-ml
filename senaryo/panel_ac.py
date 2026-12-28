"""Senaryo panelini kamera olmadan açar: python senaryo/panel_ac.py

`senaryolar/` klasöründeki dosya değişince (Excel'de kaydedince) sayfa birkaç saniyede kendiliğinden yenilenir.
"""

from __future__ import annotations

import argparse
import sys
import time
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "canli"))
from panel import Panel
from yorumla import hepsi


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--acma", action="store_true", help="tarayıcıyı kendiliğinden açma")
    a = p.parse_args()
    print("Senaryolar yorumlanıyor...", flush=True)
    for s in hepsi():
        print(f"  {s['dosya']}: {'HATA, ' + s['hata'] if 'hata' in s else s['ad']}", flush=True)
    panel = Panel([], [], {}, a.port, kamera=False)
    print(f"Panel: {panel.adres} | çıkış: Ctrl+C", flush=True)
    if not a.acma:
        webbrowser.open(panel.adres)
    try:
        while True:
            time.sleep(0.5)  # Windows'ta süresiz Event.wait() Ctrl+C'yi duymuyor
    except KeyboardInterrupt:
        panel.kapat()


if __name__ == "__main__":
    main()

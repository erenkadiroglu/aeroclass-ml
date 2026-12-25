"""Sistem doğrulaması: canlı program, kişinin kendi gerçek kaydında yönergeyle yapılan olayları yakalıyor mu?

Model sonuçları (RAF-DB, RLDD, DAiSEE) modellerin hiç görmediği kişilerde ölçülür. Bu test başka bir soruyu cevaplar: panelin sınıfta
verdiği kararlar, doğrudan görülen olaylarda ne kadar doğru? Kayıt yalnızca test içindir, hiçbir modelin eğitiminde kullanılmaz.

    python canli/sistem_testi.py kaydet --ad eren          # yaklaşık 11 dakika; ekrandaki yönergeler ve bip sesleri izlenir
    python canli/sistem_testi.py degerlendir veri/sistem_testi/eren_*.mp4

- Her olayın başlangıç ve bitiş anı, yönerge ekranda belirdiği anda kendiliğinden yazılır; sonradan elle etiketleme yoktur.
- Değerlendirme, canlı programın aynı sınıfını (Analiz) aynı ayarlarla çalıştırır; kareler kayıttaki zamanlarıyla verilir.
- Kaydı kişi kendisi başlatır. Video `veri/` altında kalır ve depoya girmez; değerlendirmeden sonra silinebilir. Sonuç tabloları
  yalnızca sayı içerir.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parents[1]
KLASOR = KOK / "veri" / "sistem_testi"
SONUC = KOK / "sonuclar" / "canli"
DINLEN_SN, ALISMA_SN = 15, 120

# (tür, yönerge, süre sn, kaç kez). Sıra, alışma döneminden sonra sabit tohumla karıştırılır; uykulu davranış en sonda.
OLAYLAR = [
    ("goz", "Gözlerini kapat, bip sesinde aç", 4, 5),
    ("telefon", "Telefonu eline al ve ekranına bak", 12, 3),
    ("bas", "Başını SAĞA çevir, bip sesinde dön", 10, 2),
    ("bas", "Başını SOLA çevir, bip sesinde dön", 10, 2),
    ("mutlu", "Gülümse", 6, 3),
    ("saskin", "Şaşır: kaşlarını kaldır, ağzını aç", 6, 3),
    ("yok", "Kadrajdan çık, bip sesinde geri dön", 10, 2),
]
UYKULU = ("uykulu", "Uykulu gibi davran: gözlerini sık sık 2-3 sn kapat, başın düşsün", 60)
DINLENME = ("normal", "Normal otur, ekrana bak")

# Olay türü → (panelde ne görülmeli, kabul penceresi: başlangıçtan önce/bitişten sonra sn). Gecikme payı, kararın dayandığı süreden gelir:
# telefon son 4 sn'deki taramaların çoğu, baş yönü son 5 sn, ifade son 1,5 sn'nin ortalaması, uykululuk son 1 dk.
OLCUT = {
    "goz": ("1,5 sn'den uzun göz kapanması ölçülür", 0, 1),
    "telefon": ("durum: dikkati dağınık, neden: telefon", 0, 4),
    "bas": ("durum: dikkati dağınık, neden: başka yöne bakıyor", 0, 4),
    "mutlu": ("ifade: mutlu", 0, 3),
    "saskin": ("ifade: şaşkın", 0, 3),
    "yok": ("kişi sayısı 0", -2, 2),
    "uykulu": ("durum: uykulu", 0, 30),
}
GOZ_KAPALI, GOZ_EN_AZ_SN = 0.6, 1.5  # yorgunluk/oznitelik.py ile aynı kapanma eşiği


def senaryo(tohum: int = 0) -> list[tuple[str, str, float]]:
    olaylar = [(t, m, s) for t, m, s, n in OLAYLAR for _ in range(n)]
    random.Random(tohum).shuffle(olaylar)
    plan = [(*DINLENME, ALISMA_SN)]
    for o in [*olaylar, UYKULU]:
        plan += [o, (*DINLENME, DINLEN_SN if o[0] != "uykulu" else 40)]
    return plan


def bip(uzun: bool = False) -> None:
    try:
        import winsound

        winsound.Beep(1200 if uzun else 900, 350 if uzun else 180)
    except ImportError:
        print("\a", end="", flush=True)


@lru_cache
def _yazi_tipi(boy: int):
    from matplotlib import font_manager
    from PIL import ImageFont

    return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), boy)


def ekran(kare: np.ndarray, satirlar: list[tuple[str, int, tuple[int, int, int]]]) -> np.ndarray:
    """Ayna görüntüsü üzerine büyük yazı. Kayda ayna olmayan özgün kare yazılır."""
    from PIL import Image, ImageDraw

    g = Image.fromarray(cv2.cvtColor(cv2.flip(kare, 1), cv2.COLOR_BGR2RGB))
    c, y = ImageDraw.Draw(g), 12
    for metin, boy, renk in satirlar:
        f = _yazi_tipi(boy)
        c.rectangle((0, y - 6, g.width, y + boy + 8), fill=(15, 15, 15))
        c.text((14, y), metin, font=f, fill=renk)
        y += boy + 18
    return cv2.cvtColor(np.asarray(g), cv2.COLOR_RGB2BGR)


def kaydet(ad: str, kamera: int) -> None:
    KLASOR.mkdir(parents=True, exist_ok=True)
    kok = KLASOR / f"{ad}_{datetime.now():%Y%m%d_%H%M}"
    c = cv2.VideoCapture(kamera)
    tamam, kare = c.read()
    if not tamam:
        raise SystemExit("Kamera açılamadı.")
    yaz = cv2.VideoWriter(str(kok.with_suffix(".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), 20, kare.shape[1::-1])
    plan, zaman, olaylar = senaryo(), [], []
    print(f"Toplam {sum(p[2] for p in plan) / 60:.0f} dakika. Kayıt: {kok}.mp4 | durdurmak için q", flush=True)
    for i in range(5, 0, -1):  # hazırlık: kaydedilmez
        bas = time.monotonic()
        while time.monotonic() - bas < 1:
            tamam, kare = c.read()
            cv2.imshow("Sistem testi", ekran(kare, [(f"Başlıyor: {i}", 48, (255, 255, 255)), ("Kameraya önden bak, yüzün tam görünsün.", 26, (200, 200, 200))]))
            cv2.waitKey(1)
    t0, durdu = time.monotonic(), False
    for no, (tur, metin, sure) in enumerate(plan):
        bas = time.monotonic() - t0
        if tur != "normal":
            bip(uzun=True)
        sonraki = next((p for p in plan[no + 1 :] if p[0] != "normal"), None)
        while (t := time.monotonic() - t0) - bas < sure:
            tamam, kare = c.read()
            if not tamam:
                continue
            yaz.write(kare)
            zaman.append(round(t, 4))
            kalan = sure - (t - bas)
            satir = [(metin, 40, (255, 220, 90) if tur != "normal" else (255, 255, 255)), (f"{kalan:4.0f} sn   ·   {no + 1}/{len(plan)}", 26, (200, 200, 200))]
            if tur == "normal" and kalan < 4 and sonraki:
                satir.append((f"Hazırlan: {sonraki[1]}", 28, (120, 220, 255)))
            cv2.imshow("Sistem testi", ekran(kare, satir))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                durdu = True
                break
        if tur != "normal":
            bip()
            olaylar.append({"tur": tur, "yonerge": metin, "bas": round(bas, 3), "son": round(time.monotonic() - t0, 3)})
        if durdu:
            break
    c.release()
    yaz.release()
    cv2.destroyAllWindows()
    np.savetxt(kok.with_name(kok.name + "_zaman.csv"), zaman, fmt="%.4f")
    bilgi = {"alisma_sn": ALISMA_SN, "tamamlandi": not durdu, "olaylar": olaylar}
    kok.with_suffix(".json").write_text(json.dumps(bilgi, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Bitti{' (yarıda kesildi)' if durdu else ''}: {len(olaylar)} olay, {len(zaman)} kare. Değerlendirmek için:")
    print(f"python canli/sistem_testi.py degerlendir {kok}.mp4")


def isle(video: Path, yolo: str, duygu: list[Path] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kaydı canlı programdan geçirir. (yarım saniyelik kararlar, göz ölçümleri)."""
    sys.path.insert(0, str(KOK / "canli"))
    from calistir import SINIFLAR, Analiz, varsayilan

    zaman = np.loadtxt(video.with_name(video.stem + "_zaman.csv"), ndmin=1)
    a = Analiz(yolo, duygu or varsayilan(), en_cok_yuz=4, bekle=True)
    c, karar, goz, son, okunan = cv2.VideoCapture(str(video)), [], {}, -1.0, {}
    for i, t in enumerate(zaman):
        tamam, kare = c.read()
        if not tamam:
            break
        a.adim(kare, float(t))
        for k in a.kisiler.values():  # göz ölçümleri: her ölçüm bir kez alınır
            for m in k.olcum:
                if m[0] > okunan.get(id(k), -1):
                    goz[m[0]] = (m[1], m[2])
            if k.olcum:
                okunan[id(k)] = k.olcum[-1][0]
        if t - son >= 0.5:
            son = t
            canli = [k for k in a.kisiler.values() if t - k.son <= a.taze]
            k = max(canli, key=lambda k: (k.kutu[2] - k.kutu[0]) * (k.kutu[3] - k.kutu[1]), default=None)
            d = a.durumu(k, t) if k else None
            yuz = k is not None and t - k.yuz_son <= 2 and bool(k.duygu)
            karar.append({"t": float(t), "sayi": a.sayi, "durum": d[0] if d else "", "neden": d[1] if d else "",
                          "ifade": SINIFLAR[int(np.mean(k.duygu, axis=0).argmax())] if yuz else "", "yorgun": k.yorgun if k else None})  # fmt: skip
        if i % 1000 == 0:
            print(f"  {video.name}: {t / zaman[-1]:.0%}", flush=True)
    a.kapat()
    g = pd.DataFrame([(t, y, e) for t, (y, e) in sorted(goz.items())], columns=["t", "yuz", "ear"])
    return pd.DataFrame(karar), g


def kapanmalar(g: pd.DataFrame) -> list[tuple[float, float]]:
    """Göz kapanmaları (başlangıç, bitiş). Açık göz düzeyi, canlıdaki gibi son 30 saniyenin 90. yüzdeliği."""
    g = g[g.yuz > 0].dropna().reset_index(drop=True)
    if g.empty:
        return []
    acik = np.array([np.percentile(g.ear[(g.t > t - 30) & (g.t <= t)], 90) for t in g.t])
    kapali = (g.ear / (acik + 1e-6) < GOZ_KAPALI).values
    sonuc, bas = [], None
    for i, (t, k) in enumerate(zip(g.t, kapali, strict=True)):
        kopuk = i > 0 and t - g.t[i - 1] > 0.4  # ölçüm kesildiyse kapanma da biter
        if bas is not None and (not k or kopuk):
            sonuc.append((bas, g.t[i - 1]))
            bas = None
        if k and bas is None:
            bas = t
    if bas is not None:
        sonuc.append((bas, g.t.iloc[-1]))
    return [(b, s) for b, s in sonuc if s - b >= GOZ_EN_AZ_SN]


def puanla(karar: pd.DataFrame, goz: pd.DataFrame, senaryo_: dict) -> tuple[pd.DataFrame, dict]:
    """(olay başına sonuç, normal oturuştaki yanlış alarmlar)."""
    olaylar, kapanma, satir = senaryo_["olaylar"], kapanmalar(goz), []
    for o in olaylar:
        _, once, sonra = OLCUT[o["tur"]]
        a, b = o["bas"] + once, o["son"] + sonra
        p = karar[(karar.t >= a) & (karar.t <= b)]
        if o["tur"] == "goz":
            ilk = [k[0] for k in kapanma if k[1] >= a and k[0] <= b]
        elif o["tur"] in ("telefon", "bas"):
            ilk = p.t[p.neden == ("telefon" if o["tur"] == "telefon" else "başka yöne bakıyor")].tolist()
        elif o["tur"] in ("mutlu", "saskin"):
            ilk = p.t[p.ifade == ("mutlu" if o["tur"] == "mutlu" else "şaşkın")].tolist()
        elif o["tur"] == "yok":
            q = p[(p.t >= o["bas"] + 2) & (p.t <= o["son"])]
            ilk = q.t[q.sayi == 0].tolist() if len(q) and (q.sayi == 0).mean() > 0.5 else []
        else:
            ilk = p.t[p.durum == "uykulu"].tolist()
        satir.append({**o, "yakalandi": bool(ilk), "gecikme_sn": round(max(0.0, ilk[0] - o["bas"]), 2) if ilk else None})

    # Normal oturuş: alışma döneminden sonra, olaylar arasındaki dinlenmeler. Olay bittikten sonraki kabul payı ve uykulu davranışın
    # etkisinin sürdüğü 60 sn dışarıda bırakılır.
    def olayda(t: float) -> bool:
        return any(o["bas"] - 1 <= t <= o["son"] + (60 if o["tur"] == "uykulu" else OLCUT[o["tur"]][2] + 1) for o in olaylar)

    n = karar[(karar.t >= senaryo_["alisma_sn"]) & ~karar.t.map(olayda)]
    sure = 0.5 * len(n)  # kararlar yarım saniyede bir
    yanlis_goz = sum(1 for k in kapanma if not olayda(k[0]) and k[0] >= senaryo_["alisma_sn"])
    # Kişi sayısı: kadrajdan çıkılan anlar (±2 sn) dışında kamerada tam bir kişi vardır; ilk 5 sn takip oturur.
    bir = karar[(karar.t >= 5) & ~karar.t.map(lambda t: any(o["bas"] - 2 <= t <= o["son"] + 2 for o in olaylar if o["tur"] == "yok"))]
    yanlis = {
        "Normal oturuş (sn)": round(sure),
        "Kişi sayısı doğru (kararların oranı)": (bir.sayi == 1).mean(),
        "Telefon yanlış alarmı": (n.neden == "telefon").mean(),
        "Başka yöne bakıyor yanlış alarmı": (n.neden == "başka yöne bakıyor").mean(),
        "Dikkati dağınık (her nedenle)": (n.durum == "dikkati dağınık").mean(),
        "Uykulu yanlış alarmı": (n.durum == "uykulu").mean(),
        "Göz kapanması yanlış alarmı (dakikada)": yanlis_goz / max(sure / 60, 1e-6),
        "İfade nötr okundu": (n.ifade[n.ifade != ""] == "nötr").mean(),
    }
    return pd.DataFrame(satir), yanlis


def degerlendir(videolar: list[Path], yolo: str, duygu: list[Path] | None = None) -> None:
    olay, yanlis = [], []
    for v in videolar:
        s = json.loads(v.with_suffix(".json").read_text(encoding="utf-8"))
        if not s["olaylar"]:
            print(f"{v.name}: kayıt ilk hareketten önce durdurulmuş (0 olay), atlandı.")
            continue
        if not s["tamamlandi"]:
            print(f"{v.name}: kayıt yarıda kesilmiş, yalnız tamamlanan {len(s['olaylar'])} olay puanlanır.")
        karar, goz = isle(v, yolo, duygu)
        karar.to_csv(v.with_name(v.stem + "_kararlar.csv"), index=False)
        o, y = puanla(karar, goz, s)
        olay.append(o.assign(kayit=v.stem))
        yanlis.append({"kayit": v.stem, **y})
    if not olay:
        raise SystemExit("Puanlanacak olay yok. Kaydı yeniden al ve sonuna kadar bekle: 'q' yalnız kaydı iptal etmek için.")
    o = pd.concat(olay, ignore_index=True)
    ozet = o.groupby("tur", sort=False).agg(olay=("yakalandi", "size"), yakalanan=("yakalandi", "sum"), gecikme=("gecikme_sn", "median")).reset_index()
    ozet.insert(1, "beklenen", ozet.tur.map(lambda t: OLCUT[t][0]))
    ozet["oran"] = (ozet.yakalanan / ozet.olay).round(3)
    ozet.loc[len(ozet)] = ["toplam", "", int(ozet.olay.sum()), int(ozet.yakalanan.sum()), o.gecikme_sn.median(), round(o.yakalandi.mean(), 3)]
    y = pd.DataFrame(yanlis)
    SONUC.mkdir(parents=True, exist_ok=True)
    ozet.round(2).to_csv(SONUC / "sistem_testi.csv", index=False)
    y.round(3).to_csv(SONUC / "sistem_testi_yanlis_alarm.csv", index=False)
    o.to_csv(SONUC / "sistem_testi_olaylar.csv", index=False)
    print(ozet.round(2).to_string(index=False))
    print(y.drop(columns="kayit").mean().round(3).to_string())


def main() -> None:
    p = argparse.ArgumentParser()
    alt = p.add_subparsers(dest="is_", required=True)
    k = alt.add_parser("kaydet")
    k.add_argument("--ad", required=True, help="dosya adı; kimlik değil, örn. kisi1")
    k.add_argument("--kamera", type=int, default=0)
    d = alt.add_parser("degerlendir")
    d.add_argument("videolar", type=Path, nargs="+")
    d.add_argument("--yolo", default="yolo26x.pt")
    d.add_argument("--duygu", type=Path, nargs="+", help="verilmezse canlıdaki model")
    a = p.parse_args()
    if a.is_ == "kaydet":
        kaydet(a.ad, a.kamera)
    else:
        degerlendir(a.videolar, a.yolo, a.duygu)


if __name__ == "__main__":
    main()

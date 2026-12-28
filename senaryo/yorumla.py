"""Sınıf ortamı senaryolarını eğitilmiş modellere yorumlatır: python senaryo/yorumla.py senaryolar/01_*.csv

Senaryo yalnızca ortamı anlatır: sıcaklık, nem, CO₂, ışık, havalandırma, dış hava (biçimi: docs/SENARYO.md). İnsanlar canlı
kameradan gelir: kamera programı açıkken kişi sayısı ve durum payları senaryonun üstüne yazılır. Modeller senaryoyla
eğitilmez ve başarı ölçümünde senaryo kullanılmaz.

Yeni bir bölüm eklemek için `senaryo/ek_*.py` dosyası yazılır; burada bir şey değiştirmek gerekmez.
"""

from __future__ import annotations

import csv
import functools
import importlib.util
import io
import sys
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parents[1]
SENARYOLAR, MODELLER, ARALIKLAR = KOK / "senaryolar", KOK / "modeller", KOK / "sonuclar" / "senaryo" / "araliklar.csv"
sys.path.insert(0, str(KOK / "sinif_durumu"))
from sinif_model import Modeller, ariza, klima_karari, klima_satiri

ADIM, PENCERE = 10, 7  # dakika; klima ve sensör modelleri son 7 adıma (1 saat) bakar
HACIM = 461.48  # m³; kişi sayısı modelinin eğitildiği derslik

# sütun: (açıklama, birim, yazılabilecek en küçük ve en büyük değer)
SUTUNLAR = {
    "kisi": ("Kişi sayısı (kamera kapalıyken kullanılır)", "kişi", 0, 500),
    "sicaklik": ("Sınıf sıcaklığı (ana sensör)", "°C", -20, 60),
    "sicaklik_orta": ("Orta sensörün sıcaklığı", "°C", -20, 60),
    "sicaklik_sag": ("Sağ sensörün sıcaklığı", "°C", -20, 60),
    "nem": ("Sınıfın nemi", "%", 0, 100),
    "dis_sicaklik": ("Dış sıcaklık", "°C", -40, 55),
    "dis_nem": ("Dış nem", "%", 0, 100),
    "co2": ("CO₂", "ppm", 300, 10000),
    "isik": ("Işık", "lüks", 0, 100000),
    "havalandirma": ("Havalandırmanın açıklığı", "%", 0, 100),
}
BASAMAKLI = {"kisi"}  # aradaki dakikalarda son değer sürer; diğerleri doğrusal tamamlanır
METIN = {"not"}


class SenaryoHatasi(ValueError):
    """Dosyadaki hata; mesaj, senaryoyu yazan kişiye gösterilir."""


# ------------------------------------------------------------------------------------------------ okuma
def _saat(v) -> int:
    s = str(v).strip().replace(".", ":")
    try:
        sa, dk = (int(x) for x in s.split(":")[:2])
        if 0 <= sa < 24 and 0 <= dk < 60:
            return sa * 60 + dk
    except ValueError:
        pass
    raise SenaryoHatasi(f"saat anlaşılmadı: {v!r}. Örnek: 09:30")


def _hucreler(yol: Path) -> list[list[str]]:
    if yol.suffix.lower() == ".xlsx":
        t = pd.read_excel(yol, header=None, dtype=object)
        return [["" if pd.isna(v) else str(v) for v in s] for s in t.values.tolist()]
    ham = yol.read_bytes()
    try:
        m = ham.decode("utf-8-sig")
    except UnicodeDecodeError:
        m = ham.decode("cp1254")  # Türkçe Excel'in eski CSV biçimi
    aciklama = [s for s in m.splitlines() if s.lstrip('"').startswith("#")]
    veri = [s for s in m.splitlines() if s.strip() and s not in aciklama]
    ayrac = max(";\t,", key=(veri[0] if veri else "").count)
    return [[s.strip(f'{ayrac}" ')] for s in aciklama] + list(csv.reader(io.StringIO("\n".join(veri)), delimiter=ayrac))


def oku(yol: Path) -> dict:
    """{"ad", "aciklama", "tablo"}: tablo, dakika (dk) sırasıyla dosyadaki satırlar. İlk # satırı senaryonun adıdır. Hata varsa SenaryoHatasi."""
    aciklama, satirlar = [], []
    for s in _hucreler(yol):
        s = [h.strip() for h in s]
        if not any(s):
            continue
        if s[0].startswith("#"):
            aciklama.append(" ".join(h for h in s if h).lstrip("# "))
        else:
            satirlar.append(s)
    if len(satirlar) < 2:
        raise SenaryoHatasi("başlık satırı ve en az bir ölçüm satırı gerekir")
    baslik = [h.lower() for h in satirlar[0]]
    if baslik[0] != "saat":
        raise SenaryoHatasi(f"ilk sütun 'saat' olmalı, '{satirlar[0][0]}' yazılmış")
    dolu = [h for h in baslik if h]
    if bilinmeyen := [h for h in dolu if h not in SUTUNLAR and h not in METIN | {"saat"} and not h.startswith("ek_")]:
        raise SenaryoHatasi(f"bilinmeyen sütun: {', '.join(bilinmeyen)}. Kendi bölümünüzün sütunu 'ek_' ile başlamalı")
    if len(set(dolu)) != len(dolu):
        raise SenaryoHatasi("aynı sütun iki kez yazılmış")
    kayit = []
    for s in satirlar[1:]:
        k = {"dk": _saat(s[0])}
        for ad, h in zip(baslik[1:], s[1:], strict=False):
            if not ad or not h:
                continue
            if ad in METIN:
                k[ad] = h
                continue
            try:
                k[ad] = v = float(h.replace(",", "."))
            except ValueError:
                raise SenaryoHatasi(f"{s[0]} satırında {ad} sayı değil: {h!r}") from None
            if ad in SUTUNLAR and not SUTUNLAR[ad][2] <= v <= SUTUNLAR[ad][3]:
                raise SenaryoHatasi(f"{s[0]} satırında {ad} = {h}: {SUTUNLAR[ad][2]} ile {SUTUNLAR[ad][3]} arasında olmalı")
        kayit.append(k)
    t = pd.DataFrame(kayit)
    if not t.dk.is_monotonic_increasing or t.dk.duplicated().any():
        raise SenaryoHatasi("saatler artan sırada olmalı ve tekrar etmemeli")
    return {"ad": aciklama[0] if aciklama else yol.stem, "aciklama": " ".join(aciklama[1:]), "tablo": t}


def dakikalik(t: pd.DataFrame) -> pd.DataFrame:
    """Satırlar arası dakikalar: ölçümler doğrusal, kişi sayısı basamaklı tamamlanır. İlk değerden öncesi boş kalır."""
    d = t.set_index("dk").drop(columns=[m for m in METIN if m in t]).reindex(range(int(t.dk.min()), int(t.dk.max()) + 1)).astype(float)
    for ad in d:
        d[ad] = d[ad].ffill() if ad in BASAMAKLI else d[ad].interpolate(limit_area="inside").ffill()
    return d


# ------------------------------------------------------------------------------------------------ modeller
@functools.cache
def yukle(ad: str):
    yol = MODELLER / ad
    if not yol.is_file():
        raise FileNotFoundError(f"modeller/{ad} yok")
    if ad == "sinif_durumu.npz":
        return Modeller(yol)
    return joblib.load(yol)


def _var(d: pd.DataFrame, *adlar: str) -> bool:
    return all(a in d and d[a].notna().any() for a in adlar)


def kisi_sayisi(d: pd.DataFrame, saat: np.ndarray) -> pd.DataFrame:
    """Sensörlerden kişi sayısı (SVR). Öznitelikler kisi_sayisi/veri.py ile aynıdır."""
    m, x = yukle("kisi_sayisi.joblib"), pd.DataFrame(index=d.index)
    x["co2"], x["sicaklik"], x["nem"], x["isik"], x["havalandirma"] = d.co2, d.sicaklik, d.nem, d.isik, d.havalandirma
    for n in (10, 20, 30):
        x[f"co2_fark_{n}"] = d.co2.diff(n)
    x["co2_taban_ustu"] = d.co2 - d.co2.cummin()
    x["sicaklik_fark_30"], x["nem_fark_30"] = d.sicaklik.diff(30), d.nem.diff(30)
    x["isik_ort_30"], x["havalandirma_ort_30"] = d.isik.rolling(30, min_periods=1).mean(), d.havalandirma.rolling(30, min_periods=1).mean()
    x["atilan_co2"], x["hacim"] = x.havalandirma_ort_30 / 100 * (d.co2 - 420).clip(lower=0), HACIM
    x = x.loc[saat, m["oznitelikler"]].dropna()
    return pd.DataFrame({"kisi_tahmin": np.clip(m["model"].predict(x), 0, None).round()}, index=x.index) if len(x) else pd.DataFrame()


def sinif(d: pd.DataFrame, saat: np.ndarray) -> pd.DataFrame:
    """Klima, sıcaklık sensörü ve genel durum (Hüseyin). Kurallar canlı servistekiyle aynıdır (sinif_model.py)."""
    m, r = yukle("sinif_durumu.npz"), {}
    yedekler = [y for y in ("sicaklik_orta", "sicaklik_sag") if _var(d, y)]
    yedek = d[yedekler].mean(axis=1, skipna=False) if yedekler else None
    duzen = yedekler[0].removeprefix("sicaklik_") if len(yedekler) == 1 else ""
    kisi = d.kisi if _var(d, "kisi") else d.get("kisi_tahmin")
    for dk in saat[PENCERE - 1 :]:
        p = range(dk - ADIM * (PENCERE - 1), dk + 1, ADIM)
        s, o = d.sicaklik.loc[p].values, {}
        if np.isnan(s).any():
            continue
        if yedek is not None and not np.isnan(y := yedek.loc[p].values).any():
            o["ariza"] = ariza(m, s, y, 480 <= dk < 1080, duzen) or "saglam"
        if o.get("ariza", "saglam") == "saglam" and kisi is not None and _var(d, "nem", "dis_sicaklik", "dis_nem"):
            n, q = d.nem.loc[p].values, [kisi.get(dk, np.nan), d.dis_sicaklik[dk], d.dis_nem[dk]]
            if not np.isnan([*n, *q]).any():
                o["klima_p"] = float(m.klima_olasilik([klima_satiri(s, n, q[1], q[2], q[0], dk / 60)])[0])
                o["klima"] = klima_karari(o["klima_p"])
                o["genel"] = m.kume_ad[int(m.kume([[s[-1], n[-1], q[1], s[-1] - s[0], q[0]]])[0])]
        r[dk] = o
    return pd.DataFrame.from_dict(r, orient="index")


# (ad, gereken sütunlar, fonksiyon). Sıra önemlidir: sonraki modeller öncekilerin sonucunu `d` içinde görür.
YORUMCULAR = [
    ("Sensörden kişi sayısı", ("co2", "sicaklik", "nem", "isik", "havalandirma"), kisi_sayisi),
    ("Klima, sıcaklık sensörü ve genel durum", ("sicaklik",), sinif),

]


@functools.cache
def ekler() -> list:
    """`senaryo/ek_*.py`: her biri AD, GEREKEN ve yorumla(d, saat) → DataFrame tanımlar. Bozuk dosya diğerlerini durdurmaz."""
    r = []
    for yol in sorted(Path(__file__).parent.glob("ek_*.py")):
        t = importlib.util.spec_from_file_location(yol.stem, yol)
        m = importlib.util.module_from_spec(t)
        try:
            t.loader.exec_module(m)
            r.append((m.AD, tuple(m.GEREKEN), m.yorumla))
        except Exception as e:
            print(f"{yol.name} yüklenemedi: {type(e).__name__}: {e}", flush=True)
            r.append((f"{yol.name} yüklenemedi ({type(e).__name__}: {e})", (), None))
    return r


# ------------------------------------------------------------------------------------------------ yorum
KLIMA_YAZI = {"acik": "klima açık görünüyor", "kapali": "klima kapalı görünüyor", "kararsiz": "klimanın açık olup olmadığı belli değil"}
ARIZA_YAZI = {"sicrama": "ani sıçrama var", "sabit": "sınıfın sıcaklığı değişirken 1 saattir aynı değeri gösteriyor", "uyumsuz": "diğer sensörlerle uyuşmuyor"}


def cumle(s: dict, kamera: bool = False) -> str:
    """Bir anın yorumu. Yalnızca modellerin söyledikleri cümleye dökülür; yeni bir hüküm eklenmez."""
    c = []
    if s.get("kisi_tahmin") is not None:
        c.append(f"Sensörlere göre sınıfta yaklaşık {s['kisi_tahmin']:.0f} kişi var" + (f"; {'kamera' if kamera else 'senaryoda'} {s['kisi']:.0f} kişi{' sayıyor' if kamera else ' var'}." if s.get("kisi") is not None else "."))
    if s.get("ariza") in ARIZA_YAZI:
        c.append(f"Sıcaklık sensörü arızalı olabilir: {ARIZA_YAZI[s['ariza']]}. Bu yüzden klima ve genel durum söylenmiyor.")
    if s.get("klima"):
        c.append(f"Sınıfın genel durumu “{s['genel']}”; {KLIMA_YAZI[s['klima']]}.")
    return " ".join(c)


def _aralik_uyarilari(d: pd.DataFrame, calisan: set[str]) -> list[str]:
    r = []
    for model, ad, alt, ust in pd.read_csv(ARALIKLAR).itertuples(index=False):
        if model in calisan and _var(d, ad) and (d[ad].min() < alt or d[ad].max() > ust):
            en_az, en_cok = (f"{v:.4g}".replace(".", ",") for v in (d[ad].min(), d[ad].max()))
            r.append(f"{SUTUNLAR[ad][0]}: senaryoda {en_az}–{en_cok}, “{model}” {alt:g}–{ust:g} arasında eğitildi. Bu aralığın dışında sonuç güvenilir değildir.")
    return r


def yorumla(yol: Path, kamera: dict[str, float] | None = None) -> dict:
    """Senaryonun paneldeki hâli: 10 dakikada bir girdiler, model sonuçları ve yorum cümlesi.

    kamera: canlı kameranın o andaki özeti (`kisi`, `kamera_...`). Senaryodaki kişi sayısının yerine geçer ve bütün adımlarda aynıdır:
    "şu an kamerada görünen sınıf bu ortamda olsaydı modeller ne derdi?"."""
    s = oku(yol)
    d = dakikalik(s["tablo"])
    if kamera:
        d = d.drop(columns=[k for k in kamera if k in d]).assign(**kamera)
    saat, girdiler = np.arange(d.index[0], d.index[-1] + 1, ADIM), [a for a in SUTUNLAR if _var(d, a)]
    uyari, eksik, calisan, ek_adlar = [], [], set(), []
    isler = [(*y, False) for y in YORUMCULAR] + [(*y, True) for y in ekler()]
    for ad, gereken, f, ek in isler:
        if f is None:
            eksik.append(ad)
            continue
        if yok := [g for g in gereken if not _var(d, g)]:
            eksik.append(f"{ad}: {', '.join(yok)} sütunu yok")
            continue
        try:
            t = f(d, saat)
            d = d.join(t) if len(t) else d
        except FileNotFoundError as e:
            eksik.append(f"{ad}: {e}")
            continue
        except Exception as e:
            if not ek:
                raise
            eksik.append(f"{ad}: çalışmadı ({type(e).__name__}: {e})")  # ek bölümdeki hata diğer modelleri durdurmasın
            continue
        if not len(t):
            eksik.append(f"{ad}: {'senaryo en az 1 saat sürmeli' if f is sinif and len(saat) < PENCERE else 'senaryo çok kısa ya da ölçümler eksik'}")
            continue
        calisan.add(ad)
        ek_adlar += list(t.columns) if ek else []
    if "Klima, sıcaklık sensörü ve genel durum" in calisan:
        if "ariza" not in d:
            eksik.append("Sıcaklık sensörü: sicaklik_orta ya da sicaklik_sag sütunu yok")
        if "klima" not in d and (yok := [a for a in ("nem", "dis_sicaklik", "dis_nem") if not _var(d, a)] + ([] if _var(d, "kisi") or "kisi_tahmin" in d else ["kisi"])):
            eksik.append(f"Klima ve genel durum: {', '.join(yok)} sütunu yok")
        if ("klima" in d or "ariza" in d) and (saat[0] < 480 or saat[-1] >= 1080):
            uyari.append("Klima ve genel durum modelleri hafta içi 08.00–18.00 için eğitildi; bu saatlerin dışında sonuç güvenilir değildir.")
    if kamera and "klima" in d and kamera["kisi"] < 20:
        uyari.append(f"Kamerada {kamera['kisi']} kişi var. Klima modeli kararını en çok kişi sayısına bakarak verir ve az kişide nadiren “açık” der; “Boş” adlı genel durumlar az kişili sınıfı da kapsar. Dolu sınıfı göstermek için kişi sayısını senaryodan alın.")
    if "kisi_tahmin" in d:
        uyari.append("Sensörden kişi sayısı kalabalık derslikte düşük çıkar: test günlerinde 30'dan fazla kişi varken ortalama 21 kişi eksik saydı. Az kişide hatası 1–3 kişidir.")
        if d.co2.dropna().iloc[0] > 600:
            uyari.append("CO₂ senaryonun başında yüksek. Kişi sayısı modeli CO₂'nin günün en düşük değerinden ne kadar yükseldiğine bakar; senaryoyu sınıf boşken başlatın.")
    uyari += _aralik_uyarilari(d, calisan if "klima" in d else calisan - {"Klima, sıcaklık sensörü ve genel durum"})
    notlar = dict(s["tablo"].dropna(subset=["not"])[["dk", "not"]].values) if "not" in s["tablo"] else {}
    anlar = []
    for dk in saat:
        a = {k: None if pd.isna(v) else round(float(v), 3) if isinstance(v, (int, float, np.number)) else str(v) for k, v in d.loc[dk].items()}
        a["dk"] = int(dk)
        a["ek"] = {k: a.pop(k) for k in ek_adlar}
        a["yorum"] = cumle(a, bool(kamera))
        a["not"] = " ".join(v for k, v in notlar.items() if dk <= k < dk + ADIM)
        anlar.append(a)
    return {"dosya": yol.name, "ad": s["ad"], "aciklama": s["aciklama"], "girdiler": girdiler, "anlar": anlar, "uyari": uyari, "eksik": eksik, "kamera": bool(kamera)}


_bellek: dict[Path, tuple[float, dict]] = {}
_kilit = threading.Lock()  # panel birden çok istekten çağırır


def hepsi(klasor: Path = SENARYOLAR) -> list[dict]:
    """Klasördeki bütün senaryolar. Hatalı dosya listeden düşmez; hatası gösterilir. Değişmeyen dosya yeniden hesaplanmaz."""
    with _kilit:
        return _hepsi(klasor)


def _hepsi(klasor: Path) -> list[dict]:
    r = []
    for yol in sorted([*klasor.glob("*.csv"), *klasor.glob("*.xlsx")]):
        if yol.name.startswith(("~", "_", ".")):  # Excel'in geçici dosyası ve şablon
            continue
        try:
            z = yol.stat().st_mtime
            if _bellek.get(yol, (None,))[0] != z:
                _bellek[yol] = (z, yorumla(yol))
            r.append(_bellek[yol][1])
        except (SenaryoHatasi, OSError) as e:
            m = "dosya açılamadı; Excel'de açıksa kapatın" if isinstance(e, OSError) else str(e)
            r.append({"dosya": yol.name, "ad": yol.stem, "hata": m})
        except Exception as e:  # bir dosyadaki beklenmeyen sorun sunumda diğer senaryoları götürmesin
            r.append({"dosya": yol.name, "ad": yol.stem, "hata": f"okunamadı ({type(e).__name__}: {e})"})
    return r


if __name__ == "__main__":
    for yol in map(Path, sys.argv[1:]):
        try:
            r = yorumla(yol)
        except SenaryoHatasi as e:
            raise SystemExit(f"{yol.name}: {e}") from None
        print(f"\n{r['ad']}\n{r['aciklama']}")
        son = ""
        for a in r["anlar"]:
            if a["yorum"] and a["yorum"] != son:
                print(f"{a['dk'] // 60:02d}:{a['dk'] % 60:02d}  {a['yorum']}")
                son = a['yorum']
        for u in r["uyari"] + r["eksik"]:
            print("  !", u)

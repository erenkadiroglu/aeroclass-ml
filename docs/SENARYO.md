# Senaryo kılavuzu

Sunumda **insanlar canlı kameradan**, **sınıfın ortamı senaryodan** gelir:

| Nereden | Ne |
|---|---|
| Canlı kamera | Kişi sayısı, yüz ifadesi, yorgunluk, dikkat |
| Senaryo dosyası | Sıcaklık, nem, CO₂, ışık, havalandırma, dış hava |

Senaryodaki ortamı eğitilmiş modeller yorumlar: klima açık mı, sıcaklık sensörü sağlam mı, sınıfın genel durumu ne,
sensörlere göre kaç kişi var. Bu belge senaryonun nasıl yazıldığını ve projeye yeni bir bölümün nasıl eklendiğini anlatır.

## 1. Kurulum

Senaryo hazırlamak ve kendi bölümünüzü yazmak için kamera gerekmez. Python 3.12, 3.13 ya da 3.14 ile, proje
klasöründe sırayla (Windows PowerShell):

```bash
python -m venv .venv
```
```bash
.venv\Scripts\python -m pip install -r requirements-senaryo.txt
```
```bash
.venv\Scripts\python senaryo\panel_ac.py
```

Tarayıcıda panel açılır (`http://127.0.0.1:8765`). İnternet gerekmez. Kapatmak için pencerede Ctrl+C.

**Sunumda** kamera programı çalışır; aynı senaryolar kamera görüntüsünün altında, **Canlı** sekmesinde görünür. Bunun için
`requirements.txt` ve ifade modelleri (`modeller/duygu_clip_*.onnx`, toplam yaklaşık 2,8 GB, pakette yok) kurulu olmalıdır:

```bash
.venv\Scripts\python canli\calistir.py --kaynak 0
```

`--kaynak 0` bilgisayarın kamerasıdır. Tapo kamera için README'deki `--aeroclass` komutu kullanılır.

## 2. Senaryo yazmak

1. `senaryolar/_sablon.xlsx` dosyasını kopyalayın, adını değiştirin (ör. `05_sicak_ders.xlsx`). Alt çizgiyle başlayan dosyalar panelde görünmez.
2. İlk satıra senaryonun adını, ikinci satıra açıklamasını yazın. Bu satırlar `#` ile başlar.
3. Tabloyu doldurun, kaydedin. Panel birkaç saniyede kendiliğinden yenilenir. Dosyada hata varsa panel nerede olduğunu yazar.

Kurallar:

- Satırlar 10 dakikada bir yazılır. Daha seyrek de olabilir; aradaki sıcaklık, nem gibi ölçümler düz çizgiyle tamamlanır, kişi sayısı yeni değere kadar aynı kalır.
- Bütün sütunlar gerekmez. Bilmediğiniz sütunu boş bırakın ya da silin. Panel hangi modelin neden çalışmadığını yazar.
- Bir sütunu yalnızca ilk satırda doldurmak yeterlidir; değer sonuna kadar aynı sayılır.

| Sütun | Ne yazılır | Hangi model kullanır |
|---|---|---|
| `saat` | 09:00 gibi. Zorunlu, ilk sütun | hepsi |
| `sicaklik` | Sınıfın sıcaklığı (°C), ana sensör | klima, sensör arızası, genel durum, kişi sayısı |
| `sicaklik_orta`, `sicaklik_sag` | Diğer iki sensörün sıcaklığı; biri yeter | sensör arızası |
| `nem` | Sınıfın nemi (%) | klima, genel durum, kişi sayısı |
| `dis_sicaklik`, `dis_nem` | Dış hava (°C, %) | klima, genel durum |
| `co2`, `isik`, `havalandirma` | CO₂ (ppm), ışık (lüks), havalandırmanın açıklığı (%) | sensörden kişi sayısı |
| `kisi` | Senaryodaki kişi sayısı; aşağıdaki açıklamaya bakın | klima, genel durum |
| `not` | O anda ne olduğu | yorumun altında görünür |

### Kişi sayısı kameradan mı, senaryodan mı?

Kamera açıkken modeller kişi sayısını canlı görüntüden alır; senaryonun `kisi` sütunu kullanılmaz. Panelde **Kişi sayısı**
kutusundan "senaryodan" seçilirse sütundaki değer kullanılır. Kamera kapalıyken hep sütun kullanılır, bu yüzden boş bırakmayın.

Bu seçim klimada önemlidir. Klima modelinin eğitildiği derslikte klima çoğunlukla sınıf doluyken açılıyordu; model bunu
öğrendi. Aynı 3.360 gerçek ölçümde yalnızca kişi sayısını değiştirince modelin "açık" deme oranı: 3 kişide %5, 12 kişide
%0,3, 25 kişide %18, 31 kişide %50. Sunumda kamerada birkaç kişi varsa klima büyük olasılıkla "kapalı", genel durum "Boş…"
çıkar. Dolu sınıfı göstermek için "senaryodan" seçin ve izleyenlere bunu söyleyin.

### Telefonda

Program `--aeroclass` ile çalışıyorsa panelde ekranda duran an AeroClass uygulamasına da gider: **Analiz** ekranındaki
sınıf durumu kartında ve **Kamera analizi** ekranında canlı görüntünün altında, "Senaryo" etiketiyle görünür (uygulama
1.12.0 ve sonrası). Ek bölümlerin sonuçları da (en çok 6) karta eklenir. Sınıfta gerçek sensörler çalışıyorsa telefonda
senaryo değil, onların sonucu görünür. `panel_ac.py` telefona bir şey göndermez.

### Modellerin doğru okuması için

- **Klima, sensör arızası, genel durum:** ilk sonuç 1 saat sonra çıkar, çünkü modeller son 1 saate bakar. Senaryo en az 1,5–2 saat sürmeli ve hafta içi 08.00–18.00 arasında geçmeli.
- **Sensör arızası:** arızayı göstermek için `sicaklik` sütunu diğer iki sensörden ayrılmalı (ör. onlar 22 °C iken 30 °C) ya da onlar 1,5 °C'den fazla değişirken 1 saat aynı kalmalı. Arıza görülünce klima ve genel durum bilerek söylenmez.
- **Sensörden kişi sayısı:** senaryoyu sınıf boşken başlatın; model CO₂'nin günün en düşük değerinden ne kadar yükseldiğine bakar. `co2`, `sicaklik`, `nem`, `isik`, `havalandirma` sütunlarının hepsi gerekir. Az kişide hatası 1–3 kişidir. 30'dan kalabalık derslikte test günlerinde ortalama 21 kişi eksik saydı. Senaryodaki CO₂ kalabalık bir sınıfı anlatırken kamerada az kişi varsa iki sayı doğal olarak farklı çıkar.
- Değerler modellerin eğitildiği aralığın dışına çıkarsa panel uyarır (`sonuclar/senaryo/araliklar.csv`).

### Örnekler

`senaryolar/` klasöründeki 01–04 numaralı dosyalar uydurma değildir; açık verideki gerçek kayıtlardan kesildi
(`senaryo/hazirla.py`). Yeni senaryo yazarken bunların değerlerini örnek alın. CESI günleri (01–03) son modellerin
eğitiminde de vardı; bu yüzden örnekler başarı kanıtı değildir. Başarı sayıları **Modeller** sekmesindedir.

## 3. Yeni bölüm eklemek

CO₂ ve sıcaklık tahmini, ortamın dikkate etkisi ve öneri bölümü için `senaryo/` klasörüne `ek_` ile başlayan bir dosya
eklemek yeterlidir; başka dosya değişmez. Örnek, `senaryo/ek_co2.py`:

```python
from pathlib import Path

import joblib
import pandas as pd

AD = "CO₂ tahmini"
GEREKEN = ["co2", "kisi"]  # bu sütunlar yoksa bölüm çalışmaz, panel nedenini yazar
MODEL = joblib.load(Path(__file__).resolve().parents[1] / "modeller" / "co2_tahmin.joblib")


def yorumla(d, saat):
    """d: dakikada bir satırlı ortam (indeks: gece yarısından beri dakika). saat: sonuç istenen dakikalar (10'ar arayla)."""
    x = pd.DataFrame({"co2": d.co2, "co2_fark_10": d.co2.diff(10), "kisi": d.kisi}).loc[saat].dropna()
    return pd.DataFrame({"20_dk_sonra_co2": MODEL.predict(x)}, index=x.index)
```

Dönen tablonun her sütunu panelde görünür. Sayı ya da metin olabilir (ör. öneri cümlesi). `d` içinde şunlar vardır:

| Sütun | İçerik |
|---|---|
| Senaryonun sütunları | Yukarıdaki tablo. Kendi sütununuzun adı `ek_` ile başlamalı (ör. `ek_ses`) |
| `kisi_tahmin`, `ariza`, `klima`, `klima_p`, `genel` | Önceki modellerin sonuçları; 10 dakikada bir doludur |
| `kamera_odaklanmis`, `kamera_dikkati_daginik`, `kamera_uykulu` | Canlı kameradaki kişilerin durum payları (0–1), son 5 saniye |
| `kamera_yorgunluk` | Canlı kameradaki ortalama yorgunluk (0–1) |

- `kamera_…` sütunları yalnızca kamera açıkken, durum ölçülmüşken ve kişi sayısı "kameradan" seçiliyken vardır. `GEREKEN` listesine yazarsanız bölüm kamera kapalıyken çalışmaz; yoksa kodda `"kamera_uykulu" in d` ile bakın.
- `ek_*.py` değişince programı kapatıp yeniden açın.
- Eğitim kodunuzu kendi klasörüne (ör. `co2_tahmini/`), sonuç tablolarını `sonuclar/co2_tahmini/` altına koyun.
- Kamera programı ayrıca `veri/canli/dakika.csv` dosyasına dakikada bir satır sayı yazar (sütunlar: [PLAN.md](PLAN.md)).

Eğitim için hazır gerçek veriler: SDU (CO₂, sıcaklık, nem, ışık, havalandırma, kişi) ve CESI (sıcaklık, nem, kişi, klima).
İndirme adresleri [VERI_KAYNAKLARI.md](VERI_KAYNAKLARI.md) içinde. SDU'yu `kisi_sayisi/veri.py`, CESI'yi `sinif_durumu/cesi.py` okur.

## 4. Uyulacak kurallar

- Eğitimde ve başarı ölçümünde yalnızca gerçek veri kullanılır. **Senaryolar elle yazıldığı için eğitime ve teste katılmaz.**
- Test günleri eğitimde bulunmaz; rastgele satır bölmesi sonucu şişirir (`sonuclar/kisi_sayisi/deneyler.csv`).
- Sunumda ortamın senaryo olduğu söylenir. Canlı olan yalnızca kameradan gelenlerdir.

# AeroClass ML: Sınıftaki insanların durumu

BİL 415 Makine Öğrenmesi dersi projesinin "insanlar ne durumda?" bölümü. Hazırlayan: **Eren KADİROĞLU**

| Bölüm | Soru | Veri (tamamı gerçek) | Yöntem |
|---|---|---|---|
| [`duygu/`](duygu) | Yüz ifadesi ne? | RAF-DB | HOG + LR/KNN/RF/SVM, sıfırdan CNN, VGG19, ResNet50, Xception |
| [`yorgunluk/`](yorgunluk) | Uyanık mı, uykulu mu? | UTA-RLDD | Yüz noktaları + NB/LR/KNN/karar ağacı/RF/SVM |
| [`dikkat/`](dikkat) | Odaklanmış mı, dikkati dağınık mı? | DAiSEE | Baş/göz hareketi + NB/LR/KNN/karar ağacı/RF/SVM |
| [`kisi_sayisi/`](kisi_sayisi) | Sensörler kaç kişi diyor? | SDU üniversite binası; etiket: kamera sayımı | Doğrusal/polinom/Ridge/Lasso/karar ağacı/RF/SVR |

Ayrıntılı plan: [docs/PLAN.md](docs/PLAN.md) · Veri kaynakları: [docs/VERI_KAYNAKLARI.md](docs/VERI_KAYNAKLARI.md)

## İlkeler

- Yapay üretilmiş veri kullanılmaz (SMOTE, GAN, MixUp, simülasyon yok).
- Test kişileri ve test günleri eğitimde hiç görülmez.
- Her tabloda hiç öğrenmeyen bir model kıyas olarak bulunur.
- Kamera görüntüsü diske yazılmaz.

## Çalıştırma

```bash
pip install -r requirements.txt
```
```bash
python kisi_sayisi/egit.py
```
```bash
python duygu/geleneksel.py
```
```bash
python yorgunluk/egit.py --olcum veri/rldd_olcum
```
```bash
python dikkat/egit.py --veri veri/daisee
```
```bash
python -m pytest testler
```

UTA-RLDD ölçümlerini çıkarmak için (96 GB toptan indirilmez, videolar tek tek işlenir):

```bash
python yorgunluk/uzaktan.py --cikti veri/rldd_olcum
```

DAiSEE ölçümleri (15 GB) de aynı yolla çıkarılır:

```bash
python dikkat/olcum.py --cikti veri/daisee
```

CNN ve transfer eğitimi GPU ister ve Kaggle'da yapılır: [`kaggle/duygu_derin.ipynb`](kaggle/duygu_derin.ipynb).

## Canlı kamera

```bash
python canli/calistir.py --kaynak 0 --goster
```

Tapo C200 için `TAPO_URL` ortam değişkeni kullanılır (biçimi dosyanın başında). Şifre koda veya depoya yazılmaz.
Dakikalık sonuçlar `veri/canli/dakika.csv` dosyasına yalnızca sayı olarak yazılır.

## Lisans

AGPL-3.0. Veri setleri bu depoda bulunmaz; her birinin kendi koşulları geçerlidir.

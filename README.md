# AeroClass ML: Sınıftaki insanların durumu

BİL 415 Makine Öğrenmesi dersi projesinin "insanlar ne durumda?" bölümü. Hazırlayan: **Eren KADİROĞLU**

| Bölüm | Soru | Veri (tamamı gerçek) | Yöntem |
|---|---|---|---|
| [`duygu/`](duygu) | Yüz ifadesi ne? | RAF-DB | HOG + LR/KNN/RF/SVM, sıfırdan CNN, VGG19, ResNet50, Xception |
| [`yorgunluk/`](yorgunluk) | Uyanık mı, uykulu mu? | UTA-RLDD | Yüz noktaları + NB/LR/KNN/karar ağacı/RF/SVM |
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
python -m pytest testler
```

GPU isteyen eğitim ve 96 GB'lık videoların işlenmesi Kaggle'da yapılır: [`kaggle/`](kaggle).

## Lisans

AGPL-3.0. Veri setleri bu depoda bulunmaz; her birinin kendi koşulları geçerlidir.

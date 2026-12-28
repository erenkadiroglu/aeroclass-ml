# Proje planı: Sınıftaki insanların durumu

**Ders:** BİL 415 Makine Öğrenmesi (Doç. Dr. Pelin Canbay)
**Bu bölümün sorumlusu:** Eren KADİROĞLU (E bölümü: Hüseyin)
**Süre:** 23–25 Aralık 2026 (3 gün; hazırlık 22 Aralık gecesi)
**Kamera:** TP-Link Tapo C200
**Güncelleme (22 Aralık):** Sensör kurulumu uzun sürdüğü için hocayla konuşuldu; sunuma yalnızca kamera götürülecek.
**Güncelleme (28 Aralık):** Sunumda insanlar canlı kameradan, sınıfın ortamı (sıcaklık, nem, CO₂, dış hava) hazırlanmış senaryolardan gelir. Senaryolar eğitime ve başarı ölçümüne katılmaz ([SENARYO.md](SENARYO.md)).

---

## 1. Kapsam

Bu bölüm tek soruya cevap verir: **Sınıftaki insanlar şu an ne durumda?**

| # | Alt problem | Öğrenme türü | Girdi | Çıktı |
|---|---|---|---|---|
| A | Duygu | Sınıflandırma, CNN + transfer öğrenme | Yüz görüntüsü | 7 ifade sınıfı |
| B | Yorgunluk | Sınıflandırma, SVM / RF | Yüz noktalarından çıkarılan öznitelikler | Uyanık / uykulu ve olasılığı |
| D | Dikkat (23 Aralık'ta eklendi) | Sınıflandırma, ders modelleri | Baş, bakış ve yüz kası hareketi | Odaklanmış / dikkati dağınık |
| C | Sensörden kişi sayısı | Regresyon | CO₂, sıcaklık, nem, ışık, havalandırma | Kişi sayısı (etiket: kameranın sayımı) |
| E | Sınıf durumu (Hüseyin; 28 Aralık'ta birleştirildi) | Sınıflandırma, aykırılık bulma, kümeleme | Son 70 dakikanın sıcaklık ve nemi, kişi sayısı, dış hava | Klima açık/kapalı, sıcaklık sensörü sağlam/arızalı, 7 genel durum |

**Enerji** ayrı bir model değildir: `enerji = 1 − yorgunluk olasılığı`. Elle yazılmış bir formül değil, B modelinin çıktısıdır.

**Kapsam dışı:** ders/toplantı süresi önerisi, ortam yorumu, tahmin ve öneri üretme. Tahmin ve öneri Emine'nin bölümüdür.

### Ekiple veri alışverişi

Bu bölüm dakikada bir satır üretir. Anahtar, AeroClass veritabanındaki `dakika` tablosuyla aynıdır (`t`: dakikanın başı,
epoch sn), böylece tablolar doğrudan birleşir.

| Sütun | Anlamı | Kim kullanır |
|---|---|---|
| `t` | Dakika | Herkes |
| `kisi_kamera` | Kameranın saydığı kişi | Hüseyin, Emine |
| `kisi_sensor` | C modelinin tahmini (canlıda boş; sensör yok) | — |
| `yuz_sayisi`, `kapsama` | Analiz edilen yüz ve bunun kişi sayısına oranı | Emine (güvenilmez dakikaları elemek için) |
| `ifade_*` (7 sütun) | İfade dağılımı, toplamı 1 (panelde korkmuş, şaşkına eklenerek gösterilir, aşağıda) | Emine |
| `yorgunluk`, `enerji` | Ortalama olasılık, 0–1 | Emine |
| `odaklanmis`, `dikkati_daginik`, `uykulu` | Yüzü okunan kişilerdeki oran, toplamı 1 | Emine: "ortamın dikkate etkisi" regresyonunun hedefi |

> **Emine için uyarı:** CO₂ tahmininde `kisi_kamera` kullanılmalı. `kisi_sensor` zaten CO₂'den hesaplandığı için onunla
> CO₂ tahmin etmek döngü oluşturur ve sonucu yapay olarak iyi gösterir.

---

## 2. Ana kararlar

| Konu | Karar | Gerekçe |
|---|---|---|
| VibeSight mi, sıfırdan mı? | **Sıfırdan, yeni depo** | VibeSight bir ürün: varsayılan duygu modeli başkasının hazır eğittiği model, enerji elle yazılmış formül, model karşılaştırması yok. Bu ders için eğitim, karşılaştırma ve ölçüm gerekli. Eski depo olduğu gibi kalır |
| VibeSight'tan alınan ders | Ana duygu verisi **renkli gerçek fotoğraf** (RAF-DB) | Eski model FER+ testinde %83,4 aldı ama canlı kamerada zayıf kaldı; belgede neden olarak 48×48 gri görüntüler gösterilmiş |
| YOLO | **Yalnızca kişi bulmak ve saymak için** | Duyguyu ve yorgunluğu kendi eğittiğimiz modeller tahmin eder; projenin ML ağırlığı oradadır |
| Eğitim yeri | Yalnızca CNN/transfer eğitimi Kaggle GPU'sunda; diğer her şey işlemcide | RLDD (96 GB) toptan indirilmez, videolar tek tek işlenir |
| Kütüphaneler | scikit-learn, PyTorch, OpenCV, MediaPipe, pandas, matplotlib | İlk ikisi, OpenCV ve pandas 1. haftada işlendi |

### Hangi YOLO?

Üreticinin sayılarına güvenmek yerine adaylar aynı fotoğraflarda ölçüldü (`canli/yolo_karsilastir.py`): COCO val2017'den rastgele
500 fotoğraf (217'sinde kişi var, 638 kişi), yalnızca "kişi" sınıfı, standart COCO ölçütleri. Bu fotoğrafları modellerin hiçbiri eğitimde görmedi.

| Model | AP | AP50 | AP (küçük kişi) | Sayım hatası (MAE) | Parametre (M) |
|---|---|---|---|---|---|
| YOLOv8m | 0,593 | 0,834 | 0,363 | 0,30 | 25,9 |
| YOLO11m | 0,610 | 0,845 | 0,393 | 0,28 | 20,1 |
| YOLO26m | 0,614 | 0,851 | 0,392 | 0,26 | 21,9 |
| YOLO26l | 0,625 | 0,855 | 0,420 | 0,27 | 26,3 |
| **YOLO26x (seçilen)** | **0,645** | **0,864** | **0,441** | 0,28 | 59,0 |
| RT-DETR-L (transformer) | 0,598 | 0,856 | 0,392 | 0,49 | 33,0 |

- Eski sürüm (YOLOv8) her ölçütte en geride. Aynı boyda YOLO26 en iyisi; büyüdükçe özellikle **uzaktaki küçük kişilerde** iyileşiyor.
- Sayım hatası (güven 0,35, 32×32 pikselden büyük kişiler) YOLO26 boyları arasında farksız; kararı küçük kişi başarısı verdi, çünkü sınıfta arka sıralar uzakta.
- YOLO yarım saniyede bir, görüntüyü bekletmeden ayrı iş parçacığında çalışır; ekran kartında YOLO26x'in süresi sorun değildir.
  Zayıf bir bilgisayarda `--yolo yolo26m.pt` ile bir alt boy seçilebilir.
- Lisans: Ultralytics AGPL-3.0'dır. Yeni depo da AGPL-3.0 ile yayımlanacak.

---

## 3. Dersle eşleşme

| Hafta | Derste işlenen | Projede nerede |
|---|---|---|
| 1 | Veri işleme, pandas, görselleştirme | Üç veri setinin temizliği, dağılım grafikleri |
| 2 | Eğitim/test, aşırı öğrenme, ön işleme, kodlama | Kişi/gün bazlı bölme, öğrenme eğrileri, `LabelEncoder`, ölçekleme |
| 3 | Doğrusal, çoklu, polinom, Lasso, Ridge, karar ağacı, RF, SVR; R², MSE, RMSE, MAE | **C'nin tamamı** |
| 4 | Naive Bayes, lojistik regresyon, KNN, karar ağacı, RF, SVM; hata matrisi, F-ölçümü, ROC-AUC, GridSearchCV | **B'nin tamamı**, A'nın geleneksel kısmı |
| 5 | PCA, K-means, silhouette | B'de PCA ile uyanık/uykulu dağılımı (kümeleme E bölümünde, Hüseyin) |
| 6 | HOG, piksel öznitelikleri, YSA, CNN, LSTM, hiperparametreler, dropout, early stopping | A: HOG + geleneksel modeller, sıfırdan CNN. B: isteğe bağlı LSTM |
| 7 | Transfer öğrenme: VGG19, ResNet50, Xception | A'nın ana modeli |
| 8 | Etik bilinç ve sorumluluk | Bölüm 8 |

**Sunumun omurgası, 6. haftadaki ödev tablosudur.** Hocanın verdiği düzen (geleneksel / derin / transfer) kendi problemimizle doldurulur:

| | LR | SVM | KNN | RF | CNN | VGG19 | ResNet50 | Xception |
|---|---|---|---|---|---|---|---|---|
| Kesinlik (precision) | | | | | | | | |
| Hassasiyet (recall) | | | | | | | | |
| Doğruluk (accuracy) | | | | | | | | |
| F-ölçümü (macro) | | | | | | | | |

---

## 4. Veri

### Sentetik veri yasağı

| Kullanılmaz | Yerine |
|---|---|
| SMOTE ve benzeri yapay örnek üretimi | Sınıf ağırlığı (`class_weight`) |
| GAN / yapay zekâ ile üretilmiş yüzler | Yalnızca gerçek fotoğraf ve videolar |
| MixUp / CutMix (iki görüntüyü karıştırma) | Dropout, early stopping, ağırlık cezası |
| Simülatör çıktısı, demo modu | Yalnızca gerçek düğümlerin kaydı |

Gerçek fotoğrafı eğitim sırasında çevirme, hafif döndürme ve parlaklık değiştirme (veri artırma) kullanılır: kaynak görüntü gerçektir,
yeni örnek uydurulmaz.

### Veri setleri

| Kullanım | Veri seti | İçerik | Kaynak ve lisans |
|---|---|---|---|
| A, ana | **RAF-DB** | 15.339 gerçek yüz fotoğrafı, 7 ifade; 12.271 eğitim, 3.068 test | Kaggle `shuvoalok/raf-db-dataset` (40 MB), lisans "Other" |
| A, ek eğitim ve dış test | **KDEF** | 70 kişinin stüdyoda poz verdiği 7 ifade, 2 oturum, 3 açı; 2.938 fotoğraf. Kişiye göre 40 / 10 / 20 | Kaggle `chenrich/kdef-database` (130 MB); asıl sahibi (Karolinska) akademik kullanım ister |
| A, ikinci sınav | **FER2013** | 48×48 gri yüzler, aynı 7 ifade | Kaggle `msambare/fer2013` (63 MB), DbCL |
| B, ana | **UTA-RLDD** | Kişi başı uyanık / az dikkatli / uykulu video. Aslı 60 kişi ve 5 kat; **Kaggle kopyasında 48 kişi, 145 video, 4 kat var** (5. kat yüklenmemiş) | Kaggle `rishab260/uta-reallife-drowsiness-dataset` (96 GB), CC0 |
| B, yedek | YawDD | Esneme videoları | Kaggle `enider/yawdd-dataset` (5,5 GB), MIT |
| C, ana | **SDU üniversite binası** | 1 derslik (84 kişilik) + 2 çalışma alanı, 44 iş günü, dakikada bir **kamera sayımı**; CO₂, sıcaklık, nem, ışık, havalandırma | Figshare 9959417, CC0; indirildi, incelendi |
| C, kıyas | **UCI Room Occupancy Estimation** | 10.129 ölçüm, 7 gün, 0–3 kişi; sıcaklık, ışık, ses, CO₂, hareket | UCI 864, CC BY 4.0; indirildi, incelendi |
| C, isteğe bağlı | AeroClass kaydı | Aralık ayında kendi düğümlerimizin yazdığı `aeroclass.db` varsa ek sınav olur | Kendi ölçümümüz |

- Kaggle satırlarındaki lisans, **yükleyen kişinin beyanıdır**. RAF-DB'nin asıl sahibi akademik kullanım ister. Bu yüzden hiçbir
  veri seti depoya konmaz, yalnızca kaynağı ve atfı yazılır.
- Popüler "Driver Drowsiness Dataset (DDD)" **bilerek seçilmedi**: RLDD videolarından kesilmiş tekil kareler. Aynı kişinin art arda
  kareleri hem eğitime hem teste düşerse başarı gerçekte olduğundan yüksek çıkar.

---

## 5. En önemli kural: doğru test

Aynı gerçek veride (UCI) aynı modelleri iki şekilde test ettik:

| Model | Rastgele %70/%30: doğruluk / F1 | **Gün bazlı**: doğruluk / F1 | Gün bazlı, ışık ve hareket sensörü olmadan |
|---|---|---|---|
| Lojistik regresyon | 0,995 / 0,984 | **0,955 / 0,864** | 0,849 / 0,552 |
| KNN | 0,993 / 0,975 | **0,956 / 0,839** | 0,830 / 0,526 |
| Random Forest | 0,998 / 0,994 | **0,944 / 0,825** | 0,859 / 0,472 |

*Hiç öğrenmeden hep "0 kişi" diyen model bile 0,812 doğruluk alıyor.*

Bundan çıkan kurallar:

1. **Rastgele bölme yanıltır.** 30 saniye arayla alınan ölçümler neredeyse aynıdır; model ezberler. C'de gün/ders, B'de kişi bazlı bölünür.
2. **Tek başına doğruluk yetmez.** Ana ölçüt macro-F1 (A, B) ve MAE'dir (C). Her tabloda "hiç öğrenmeyen model" satırı bulunur.
3. **Test kümesine bir kez bakılır.** Tüm ayarlar eğitim/doğrulama üzerinde yapılır.
4. **C'de başarı ışık sensörüne çok bağlı olabilir.** Işıklı ve ışıksız sonuç ayrı raporlanır: ışık, kişi sayısını değil "ders var" bilgisini öğretebilir.

Bu tablo sunumda bir slayt olmalı: 4. haftadaki "dengesiz veride doğruluk güvenilir değildir" anlatımının gerçek örneğidir.

---

## 6. Yöntem

### A. Duygu

1. RAF-DB hazırlanır; eğitim ve test arasında kopya görüntü var mı bakılır; eğitimin %15'i doğrulama olarak ayrılır.
2. **Geleneksel:** HOG öznitelikleri → LR, SVM, KNN, RF (GridSearchCV).
3. **Derin:** sıfırdan küçük CNN (3–4 evrişim bloğu, dropout, early stopping).
4. **Transfer:** VGG19, ResNet50, Xception; ek olarak ConvNeXt, EfficientNetV2, Swin-B ve CLIP ViT (B/16, L/14). Önce yalnızca son katman,
   sonra bütün ağ düşük öğrenme hızıyla eğitilir. Büyük ağlarda alt katmanların hızı kademeli olarak düşürülür (katman bazlı azalma).
5. Seçilen model FER2013'te hiç eğitilmeden sınanır: başka veride ne kadar düşüyor?
6. Canlı sınav: ekip üyeleri Tapo C200 önünde 2, 3, 4 ve 5 metrede ifade gösterir; yalnızca test için kullanılır.

**Sonuç (24 Aralık), RAF-DB testi, 3.068 fotoğraf (ilk dört model HOG + PCA ile):**

| Model | Kesinlik | Hassasiyet | Doğruluk | F1 (macro) |
|---|---|---|---|---|
| Hiç öğrenmeyen (en sık sınıf) | 0,055 | 0,143 | 0,386 | 0,080 |
| Lojistik regresyon | 0,506 | 0,570 | 0,624 | 0,518 |
| KNN | 0,581 | 0,464 | 0,636 | 0,499 |
| Random Forest | 0,593 | 0,454 | 0,624 | 0,471 |
| SVM (RBF) | 0,686 | 0,612 | 0,749 | 0,635 |
| CNN (sıfırdan) | 0,726 | 0,701 | 0,795 | 0,706 |
| VGG19 | 0,793 | 0,784 | 0,859 | 0,786 |
| ResNet50 | 0,616 | 0,639 | 0,729 | 0,626 |
| Xception | 0,757 | 0,753 | 0,837 | 0,753 |
| ConvNeXt-Tiny | 0,784 | 0,784 | 0,863 | 0,783 |
| EfficientNetV2-S | 0,698 | 0,713 | 0,784 | 0,701 |
| ConvNeXt-Base | 0,713 | 0,737 | 0,810 | 0,721 |
| Swin-B | 0,756 | 0,758 | 0,844 | 0,756 |
| CLIP ViT-B/16 | 0,850 | 0,841 | 0,903 | 0,845 |
| DFN CLIP ViT-L/14 | 0,752 | 0,769 | 0,843 | 0,760 |
| SigLIP 2 ViT-L/16 | 0,831 | 0,832 | 0,895 | 0,831 |
| CLIP ViT-L/14 | 0,894 | 0,879 | 0,925 | 0,886 |
| CLIP ViT-B/16 + KDEF | 0,847 | 0,836 | 0,900 | 0,841 |
| CLIP ViT-L/14 + KDEF | 0,888 | 0,882 | 0,928 | 0,884 |
| L/14 + B/16 ortalaması, ikisi de + KDEF | 0,888 | 0,878 | 0,928 | 0,883 |
| CLIP ViT-B/16 + KDEF + ExpW | 0,825 | 0,832 | 0,883 | 0,828 |
| CLIP ViT-L/14 + KDEF + ExpW | 0,867 | 0,866 | 0,908 | 0,865 |
| L/14 + KDEF, L/14 + KDEF + ExpW ve B/16 + KDEF ortalaması (önceki seçim) | 0,891 | 0,886 | 0,931 | 0,888 |
| CLIP ViT-B/16 + KDEF, küçültmeyle | 0,849 | 0,836 | 0,901 | 0,842 |
| CLIP ViT-L/14 + KDEF, küçültmeyle | 0,882 | 0,880 | 0,924 | 0,881 |
| **L/14 ve B/16 küçültmeyle, L/14 + KDEF + ExpW ortalaması (seçilen)** | **0,889** | **0,884** | **0,928** | **0,886** |

**İlk seçim (yalnız RAF-DB).** Doğrulama F1'i en yüksek tek ağ CLIP ViT-L/14'tür (0,871; ikinci CLIP ViT-B/16, 0,843). Ağ grupları açgözlü ileri seçimle
denendi (`duygu/birlestir.py`): en iyi ağdan başlanır, doğrulama F1'ini en az 0,002 artıran ağ eklenir. CLIP ViT-L'e hiçbir ağ eklenmeyince
canlıda tek ağ olarak kullanılır. Önceki seçim olan VGG19 + ConvNeXt + EfficientNet ortalamasına göre test doğruluğu **0,875 → 0,925**
(+5,0 puan; fotoğraflar 2.000 kez yeniden örneklenerek %95 aralık +3,8 / +6,1), macro-F1 0,803 → 0,886. En zor iki sınıf korkmuş
(%57 → %77) ve iğrenmiş (%64 → %79) oldu. Yayımlanmış en iyi RAF-DB sonuçları %92 civarındadır.

**Neden CLIP?** CLIP, internetten toplanmış 400 milyon fotoğraf-metin çiftiyle ön eğitilmiştir; bu veri ImageNet'in nesne
sınıflarına göre çok daha çeşitli insan fotoğrafı içerir. Aynı büyüklükteki Swin-B ve ConvNeXt-Base ImageNet ön eğitimiyle geride kaldı. ConvNeXt-Base'in eğitim kaybı
20 turun sonunda hâlâ düşüyordu: katman bazlı azalma bu derin ağın alt katmanlarını muhtemelen
fazla yavaşlattı. Yeniden ayarlanmadı, çünkü aynı süre CLIP ViT-L'e ayrıldı.

**Daha büyük ön eğitim yardım etmedi.** Aynı boyda iki ağ daha denendi: 2 milyar fotoğrafla ön eğitilmiş DFN CLIP ViT-L/14 ve
SigLIP 2 ViT-L/16. Doğrulama F1'leri 0,777 ve 0,822 ile CLIP ViT-L'in (0,871) gerisinde kaldı; ikisinde de doğrulama değeri son turlarda
duruldu, yani eğitim yarıda kalmadı. Açgözlü seçim 12 ağın hiçbirini CLIP ViT-L'e eklemedi. Ön eğitim verisinin büyüklüğü tek başına
belirleyici değil; yüz ifadesine en uygun özellikleri OpenAI CLIP'in ön eğitimi veriyor.

**Önceki grup denemesi.** CLIP'ten önce 5 ağın 31 birleşiminin hepsi denenmişti; çok seçenek arasından seçilen grubun doğrulama değeri
iyimser olur. Açgözlü seçim bu yüzden kullanılıyor. ResNet50 20 turun sonunda hâlâ öğreniyordu (eğitim kaybı 1,19); 40 tur ve öğrenme
hızı 3e-4 ile test doğruluğu **0,823**'e çıktı, yani düşük sonuç modelden değil eğitim süresinden kaynaklanıyordu.

**Poz verilmiş yüzler: KDEF dış testi.** Canlı denemede bazı ifadeler hiç görünmüyordu. Bunu kayıt almadan ölçmek için KDEF kullanıldı
(Lundqvist ve ark., 1998): 70 kişinin stüdyoda kameraya bakarak yaptığı 7 ifade, iki oturum, üç açı; 2.938 fotoğraf. Fotoğraflar canlı
programın yüz hattından geçirildi (MediaPipe noktaları ve hizalama; 4'ünde yüz bulunamadı). Kişiye göre bölündü: 40 eğitim, 10 doğrulama,
20 test kişisi (`duygu/kdef.py`). Kaggle kopyasında dosya adları kişiyi söylemiyor; aynı kişinin iki oturumu yüz tanıma vektörleriyle
(FaceNet) eşleştirildi, 140 grubun hepsinin tek bir karşılıklı eşi vardı ve 70 çift gözle doğrulandı.

RAF-DB ile eğitilen CLIP ViT-L, 20 test kişisinde (837 fotoğraf) sınıf başına:

| Model | Doğruluk | şaşkın | korkmuş | iğrenmiş | mutlu | üzgün | kızgın | nötr |
|---|---|---|---|---|---|---|---|---|
| VGG19 (RAF-DB) | 0,644 | 0,98 | 0,09 | 0,71 | 0,99 | 0,79 | 0,13 | 0,83 |
| CLIP ViT-L/14 (RAF-DB) | 0,723 | 0,99 | **0,13** | 0,81 | 1,00 | 0,95 | **0,25** | 0,93 |
| CLIP ViT-L/14 + KDEF | 0,919 | 0,98 | 0,75 | 0,92 | 1,00 | 0,96 | 0,88 | 0,94 |
| L/14 + B/16 ortalaması | 0,924 | 0,98 | 0,77 | 0,93 | 1,00 | 0,94 | 0,88 | 0,96 |
| CLIP ViT-L/14 + KDEF + ExpW | 0,902 | 0,99 | 0,70 | 0,88 | 1,00 | 0,96 | 0,88 | 0,91 |
| Üçlü ortalama, ExpW ağı ile (önceki seçim) | 0,921 | 0,98 | 0,76 | 0,90 | 1,00 | 0,97 | 0,90 | 0,94 |
| CLIP ViT-L/14 + KDEF, küçültmeyle | 0,925 | 0,98 | 0,75 | 0,91 | 1,00 | 0,97 | 0,91 | 0,96 |
| **Üçlü ortalama, küçültmeli iki ağ ile (seçilen)** | **0,925** | 0,99 | 0,75 | 0,91 | 1,00 | 0,97 | 0,91 | 0,95 |

Korkmuşların %63'ü şaşkın, kızgınların %52'si iğrenmiş okunuyordu. Neden: RAF-DB'deki kızgın yüzlerin çoğu bağıran, ağzı açık yüzlerdir;
ağzı kapalı, kaşları çatık bir kızgınlığı model hiç görmemişti. Hizalama sebep değil: üç hizalama yöntemi (iki nokta, üç nokta en küçük
kareler, yalnız gözler) aynı sonucu verdi.

Düzeltme: CLIP ViT-L ve ViT-B, RAF-DB ile KDEF'in 40 eğitim kişisi birlikte eğitildi (`derin.py --kdef`); en iyi tur, RAF-DB ve KDEF
doğrulamasının birlikte macro-F1'ine göre seçildi. Tablodaki "Doğrulama F1" bu iki ağ için birleşik doğrulamadır. Açgözlü seçim aynı
birleşik doğrulamayla tekrarlandı (`birlestir.py --kdef`): L/14'e B/16 eklenince doğrulama F1'i 0,894 → 0,898 arttı (eşik 0,002), grup seçildi.
Sonuç: KDEF test kişilerinde **0,723 → 0,924** (+20,1 puan; kişiler 2.000 kez yeniden örneklenerek %95 aralık +17,4 / +22,8), korkmuş
%13 → %77, kızgın %25 → %88. RAF-DB testi düşmedi: 0,925 → 0,928 (%95 aralık −0,5 / +1,0 puan). RAF-DB'de korkmuş %77'den %72'ye indi
(74 fotoğraf), kızgın %86'dan %90'a çıktı. KDEF'te hâlâ en zor sınıf korkmuş: %19'u şaşkın okunuyor; iki ifade de kaşları kaldırıp
gözleri açar, fark ağız ve alındadır.

**Daha fazla gerçek fotoğraf: ExpW.** Korkmuş ve şaşkını ayırmak için ExpW eklendi (Zhang ve ark., 2018; internetten toplanmış
91.793 yüz, 7 ifade). Kutusu 48 pikselden küçük yüzler atıldı, her sınıftan en çok 4.000 yüz rastgele alındı ve canlı programın yüz
hattıyla hizalandı (`duygu/expw.py`): 24.313 yüz seçildi, 2.427'sinde yüz bulunamadı. RAF-DB ve KDEF doğrulama-test fotoğraflarının
kopyaları yüz tanıma vektörleriyle (FaceNet, kosinüs benzerliği > 0,9) arandı ve 17 kopya atıldı; eşik, gerçek kopyalarda 0,97–0,99,
farklı RAF-DB yüzlerinde en çok 0,88 ölçülerek seçildi. Eğitime 21.439 ExpW yüzü eklendi, ama korkmuş yalnız **917** tane: ExpW'de de az.
ExpW yalnızca eğitimde kullanıldı; doğrulama ve test aynı kaldı (`derin.py --kdef --expw`).

Tek başına iki ExpW ağı da doğrulamada gerisinde kaldı: L/14 0,894 → 0,882, B/16 0,875 → 0,856. Açgözlü seçim yine de L/14 + KDEF'e
ExpW'li L/14'ü ekledi (doğrulama F1 0,894 → 0,898), sonra B/16'yı (0,901); aynı kuralla seçildiği için canlıya bu üçlü alındı.
Testte önceki ikiliye göre fark ölçülemeyecek kadar küçük: RAF-DB **0,928 → 0,931** (%95 aralık −0,2 / +0,7 puan), KDEF
**0,924 → 0,921** (kişiler yeniden örneklenerek −1,3 / +0,8 puan). RAF-DB'de korkmuş %72 → %77 (74 fotoğraf), şaşkın %91 → %90;
KDEF'te korkmuş %77 → %76. Yani ExpW korkmuş sorununu çözmedi; eksik olan, ağzı kapalı ve kaşları kalkık korkmuş yüzlerdir.
Bedeli hızdır: üçlü, ikiliden yaklaşık 1,8 kat fazla hesap ister. `duygu_clip_vit_l_kdef_expw.onnx` bilgisayarda yoksa canlı
program kendiliğinden önceki ikiliyi kullanır.

**Uzaktaki öğrenci: küçük yüzler.** Tapo C200'de yüz 2–5 metrede yaklaşık 48–80 piksel genişliğinde görünür; canlı program 48 pikselden
küçük yüzde ifade okumaz. Test fotoğrafları ise keskindir. Bunu ölçmek için doğrulama ve test fotoğrafları, yüz kamerada 32, 48, 64 ve
80 piksel görülmüş gibi küçültülüp yeniden büyütüldü (`duygu/cozunurluk.py`; 100×100 hizalı fotoğrafta yüz yaklaşık 95 piksel
genişliğindedir; canlıdaki gibi alan ortalamasıyla küçültme, doğrusal büyütme). Önceki üçlünün RAF-DB + KDEF doğrulama doğruluğu keskin
yüzde 0,925, 48 pikselde 0,906, 32 pikselde 0,874 oldu.

Düzeltme: L/14 ve B/16 aynı veriyle (RAF-DB + KDEF) yeniden eğitildi; eğitim fotoğraflarının yarısı, yüz 32–96 piksel görülmüş gibi
rastgele küçültüldü (`derin.py --kdef --kucuk`). Bu, gerçek fotoğrafın küçültülmesidir; yapay veri üretilmedi. En iyi tur, keskin ve
48 piksellik doğrulamanın ortalamasıyla seçildi. Ardından model grubu, sonuçlara bakmadan yazılan ölçütle yeniden seçildi: doğrulamanın
keskin, 80, 64 ve 48 piksellik hâllerinde macro-F1 ortalaması, yani canlıdaki yüz aralığı; açgözlü seçim, en az 0,002 artış
(`cozunurluk.py --sec`). Adaylar eski üç ağ ve iki yeni ağdı. Seçim yolu: küçültmeli L/14 (0,889) → + küçültmeli B/16 (0,895) →
+ ExpW'li L/14 (0,897); önceki üçlünün aynı ölçütteki değeri 0,889. Ağ sayısı ve hesap değişmedi. Kaggle'da aynı eğitim iki kez koştu;
aynı tohumla iki koşu aynı olasılıkları verdi.

| Yüz genişliği | Doğrulama, önceki → seçilen | RAF-DB test, önceki → seçilen (%95 aralık, puan) | KDEF test, önceki → seçilen (%95 aralık, puan) |
|---|---|---|---|
| Keskin | 0,925 → 0,928 | 0,931 → 0,928 (−0,8 / +0,3) | 0,921 → 0,925 (−0,1 / +0,8) |
| 80 piksel | 0,919 → 0,927 | 0,927 → 0,928 (−0,4 / +0,7) | 0,922 → 0,922 (−0,8 / +0,7) |
| 64 piksel | 0,919 → 0,923 | 0,923 → 0,927 (−0,2 / +0,9) | 0,919 → 0,922 (−0,5 / +1,3) |
| 48 piksel | 0,906 → 0,915 | 0,917 → 0,921 (−0,1 / +1,1) | 0,920 → 0,920 (−0,7 / +0,8) |
| 32 piksel | 0,874 → 0,892 | 0,880 → **0,891 (+0,4 / +1,8)** | 0,896 → 0,903 (−0,6 / +1,9) |

Kazanç yüz küçüldükçe büyüyor, ama testte yalnız 32 pikselde ölçülebilir (RAF-DB +1,1 puan). 48–80 pikselde yön olumlu, aralık sıfırı
içeriyor; keskin yüzde fark yok. Sonuçlardan önce yazılan ikinci kural: seçilen grubun 32 pikseldeki doğrulama doğruluğu, önceki grubun
48 pikseldekine (0,906) ulaşırsa canlıda ifade okunan en küçük yüz 32 piksele inecekti. 0,892'de kaldı; en küçük yüz **48 piksel** kaldı.
Korkmuş yine en zor sınıf: RAF-DB'de %77 → %76 (74 fotoğraf), KDEF'te %76 → %75. Küçültme gerçek kameranın bulanıklığını, sıkıştırmasını
ve ışığını tam taklit etmez; bunu canlı sınav (madde 6) ölçecek. Küçültmeli ağların dosyaları bilgisayarda yoksa canlı program
kendiliğinden önceki üçlüyü kullanır.

**Panelde altı ifade: korkmuş, şaşkınla birlikte.** Model yedi ifadeyle eğitilir, seçilir ve ölçülür; literatürle karşılaştırma bunu
gerektirir. Ama sınıfta korkuya nadiren rastlanır, korkmuş ile şaşkın da yüzde en çok karışan çifttir (ikisinde de kaşlar kalkar, gözler
açılır; canlı denemede ağzı açmak "şaşkın" okunuyordu). Bu yüzden panel korkmuşu şaşkınla tek satırda gösterir: mutlu, nötr, şaşkın,
üzgün, kızgın, iğrenmiş. Birleştirme sonuçlara bakmadan, ifadelerin anlamına göre belirlendi; satırın olasılığı iki ifadenin olasılıkları
toplamıdır (`canli/duygu_modeli.py`, `grupla`). Korkuyu eğitimden çıkarmak yerine bu yol seçildi: çıkarılsa model korkmuş bir yüzü yine
görür ve başka bir ifadeye yazar, hata yalnızca gizlenir. Önce olumlu/nötr/şaşırmış/olumsuz dört grubu denendi; canlıda fazla genel
kaldığı için bırakıldı. Dakikalık kayıttaki yedi `ifade_*` sütunu değişmedi. Ölçüm (`duygu/gruplar.py`, canlıdaki üçlü, %95 aralık
RAF-DB'de fotoğraf, KDEF'te kişi yeniden örneklenerek):

| Test | Yüz | 7 ifade | Panel, 6 ifade (%95 aralık) | Mutlu | Nötr | Şaşkın | Üzgün | Kızgın | İğrenmiş | Hep "mutlu" diyen |
|---|---|---|---|---|---|---|---|---|---|---|
| RAF-DB | Keskin | 0,928 | **0,935** (0,926 / 0,943) | 0,96 | 0,93 | 0,93 | 0,94 | 0,89 | 0,81 | 0,386 |
| RAF-DB | 48 piksel | 0,921 | 0,927 (0,918 / 0,936) | 0,96 | 0,94 | 0,91 | 0,90 | 0,89 | 0,81 | 0,386 |
| KDEF | Keskin | 0,925 | **0,951** (0,919 / 0,977) | 1,00 | 0,95 | 0,96 | 0,97 | 0,91 | 0,91 | 0,143 |
| KDEF | 48 piksel | 0,920 | 0,949 (0,922 / 0,971) | 1,00 | 0,93 | 0,95 | 0,95 | 0,93 | 0,92 | 0,143 |

"Şaşkın" satırı (korkmuş dahil) RAF-DB'de 0,93, KDEF'te 0,96 doğru okunuyor. En zor ifade artık iğrenmiş (RAF-DB 0,81): çoğunlukla üzgün
ya da nötr sanılıyor.

**Hız.** CLIP ViT-L 303 milyon parametrelidir (ONNX 1,2 GB), ViT-B 86 milyon (0,34 GB). 4 çekirdekli bir işlemcide ViT-L yüz başına
yaklaşık 1,4 saniye sürer (yüz ve aynası birlikte); bu yüzden ekran kartıyla çalıştırılmalıdır. İfade ayrı bir iş parçacığında okunur,
görüntü akışını yavaşlatmaz; panelin "ifade" süresi gerçek hızı gösterir. Ekran kartı yoksa `--duygu modeller/duygu_clip_vit_kdef.onnx`
ile yalnız ViT-B kullanılır (RAF-DB 0,900, KDEF 0,908).

Ekran kartında modeller **yarım duyarlıkla (FP16)** çalışır: ilk açılışta her modelin FP16 kopyası bir kez yazılır (`*_fp16.onnx`,
boyutun yarısı). RAF-DB ve KDEF testinden 400'er fotoğrafta (toplam 1.600 model-fotoğraf çifti) FP16, FP32 ile **her fotoğrafta aynı
sınıfı** verdi; doğruluk değişmedi, olasılıklardaki en büyük fark 0,08. ExpW'li L/14 için aynı sınama 150 + 150 fotoğrafta yapıldı:
yine her fotoğrafta aynı sınıf, en büyük fark 0,006. Küçültmeli iki ağda da (150 + 150 fotoğraf) her fotoğrafta aynı sınıf çıktı; en büyük fark 0,04. Hız kazancı dizüstü bilgisayarın ekran kartında ölçülecek.

**Dış sınav, FER2013** (7.178 fotoğraf; 48×48, gri; en sık sınıf 0,247):

| Model | RAF-DB | FER2013 | FER2013 F1 |
|---|---|---|---|
| SVM (HOG) | 0,749 | 0,291 | 0,209 |
| CNN | 0,795 | 0,466 | 0,390 |
| Xception | 0,837 | 0,488 | 0,403 |
| VGG19 | 0,859 | 0,499 | 0,422 |
| CLIP ViT-B/16 | 0,903 | 0,600 | 0,506 |
| CLIP ViT-L/14 | 0,925 | 0,634 | 0,546 |

Başarı farklı koşullarda belirgin düşüyor; canlı kamerada RAF-DB'deki doğruluk beklenmemelidir. Ama CLIP'in farkı yabancı fotoğraflarda
büyüyor: RAF-DB'de VGG19'dan 6,6 puan iyi, FER2013'te 13,5 puan. Canlı kamera da eğitim verisinden farklı olduğu için seçimin asıl kazancı
budur. FER2013'te en çok korkmuş (%14) ve kızgın (%43) zorlanıyor; korkmuşların çoğu üzgün sanılıyor. FER2013 seçim için kullanılmadı.
KDEF ile eğitilen ağlar FER2013'te ölçülmedi.

**Hedef:** RAF-DB testinde doğruluk ≥ 0,80 ve macro-F1 ≥ 0,70. Tutuldu: 0,928 ve 0,886; poz verilmiş yüzlerde (KDEF) 0,925 ve 0,924; 48 piksellik yüzlerde RAF-DB 0,921.

### B. Yorgunluk

1. RLDD videoları tek tek indirilip işlenir ve silinir (`yorgunluk/uzaktan.py`). MediaPipe her yüzde 478 nokta bulur; saniyede yaklaşık 15 kare okunur, yalnızca **sayılar** kaydedilir.
2. 30 saniyelik pencerelerden (15 saniye arayla) öznitelik çıkarılır:

| Öznitelik | Anlamı |
|---|---|
| EAR ortalaması, sapması | Göz açıklığı |
| PERCLOS | Gözün kapalı kaldığı sürenin oranı |
| Göz kırpma sayısı, ortalama ve en uzun süresi | Yorgunken kırpma uzar |
| MAR, esneme sayısı | Ağız açıklığı |
| Baş eğimi ortalaması, sapması | Öne düşme, sallanma |

3. **Kişinin kendi normali:** ilk 2 dakikanın ortalaması kişinin normali sayılır; model her ölçümün kendisini ve normalden farkını görür. Etiket gerekmez, canlıda da aynısı yapılır.
4. NB, LR, KNN, karar ağacı, **RF, SVM** ve üçünün oylaması karşılaştırılır; GridSearchCV iç döngüde de kişileri ayırır (`GroupKFold`).
5. Test, veri setinin kendi 4 katıyla: her turda 12 kişi hiç görülmemiştir.
6. Raporlanır: hata matrisi, ROC-AUC, öznitelik önemi, PCA grafiği. Ana problem uyanık/uykulu; üç sınıflı hâli ek sonuç.

**Hedef:** görülmemiş kişilerde, uyanık/uykulu ayrımında doğruluk 0,70 civarı. Düşük görünmesi normaldir: veri setinin makalesinde
insanlar bile üç sınıfta %60'ın altında kalmış. %95+ bildiren çalışmalarda önce verinin nasıl bölündüğüne bakılmalı.

**Sonuç (24 Aralık), uyanık/uykulu, 48 kişi, 3.701 pencere; test kişileri eğitimde yok:**

| Model | Doğruluk | F1 (macro) | ROC-AUC | 1 dk doğruluk | 1 dk ROC-AUC | Video doğruluğu |
|---|---|---|---|---|---|---|
| Hiç öğrenmeyen | 0,497 | 0,462 | 0,495 | 0,497 | 0,495 | 0,500 |
| Naive Bayes | 0,687 | 0,668 | 0,784 | 0,691 | 0,806 | 0,688 |
| Lojistik regresyon | 0,732 | 0,731 | 0,819 | 0,745 | 0,834 | 0,750 |
| KNN | 0,690 | 0,689 | 0,769 | 0,708 | 0,787 | 0,719 |
| Karar ağacı | 0,723 | 0,721 | 0,766 | 0,735 | 0,793 | 0,781 |
| Random Forest | 0,705 | 0,704 | 0,800 | 0,714 | 0,813 | 0,698 |
| SVM (RBF) | 0,729 | 0,727 | 0,803 | 0,738 | 0,818 | 0,740 |
| **Oylama (LR+RF+SVM) (seçilen)** | **0,739** | **0,738** | **0,820** | **0,750** | **0,834** | **0,771** |

- Hedef (0,70) tutuldu. "1 dk" sütunları, kararı art arda üç pencerenin ortalamasıyla verir; canlıda da bir dakikaya bakılır.
- Canlıda **Oylama (LR+RF+SVM)** kullanılır: kişi bazlı ROC-AUC'si en yüksek. Lojistik regresyonla farkı katlar arası sapmanın içinde, "kesin en iyisi" denemez.
  Model aynı kişilere bakılarak seçildiği için sonuç biraz iyimser olabilir.
- **Kişisel normal neden gerekli?** İlk canlı denemede (24 Aralık, laptop kamerası, loş oda) gözleri açık kişiye %99 yorgunluk yazıldı. Model herkesin
  kırpma ve göz kısma alışkanlığını aynı normale göre okuyor, karar da 2 dakika geriye bakıyordu. Kişisel normal, 0,65 eşiğinde yakalanan uykuluyu
  %51'den %56'ya çıkardı; uyanıkta yanlış alarm %11 yerine %7. Karar süresi 1 dakikaya indi.
- **Deneyin adilliği:** kişinin normali uyanık kaydından değil, üçüncü kaydından ("az dikkatli") alındı. Uyanık kaydından alınsaydı aynı çekimin
  ışığı ve oturuşu cevabı ele verirdi.
- **Uç değerler:** ölçümler eğitimde görülen %2–%98 aralığına çekilir; tek bir uzun esneme olasılığı %99'a fırlatamaz.
- **Ortam kayması:** ilk sürüm 17 öznitelik kullanıyordu. Ortamı (kamera, oturuş, konuşma) uykudan daha çok anlatan 6 öznitelik, 60 saniyelik pencerelerle
  38 DAiSEE kişisinde belirlenip çıkarıldı. Yeni pencerelerle güncel tablo: `sonuclar/yorgunluk/ortam_kaymasi.csv`.
- **Işık sınavı:** gerçek videolar karartılıp kumlandı (`canli/isik_testi.py`, 8 kişi; bu görüntüler eğitimde kullanılmaz). Yalnızca kararan görüntüde göz
  kapanmalarının %70–82'si, hem karanlık hem kumlu görüntüde %34'ü seçilebiliyor. Parlaklaştırma ve kum temizleme bunu düzeltmedi, yanlış kapanma üretti.
  Bu yüzden ışık yetmediğinde panel "ışık yetersiz" der ve uykululuk söylemez. Saniyede 30 kare ve titreyen kadraj ise sonucu değiştirmiyor.
- **Sınır:** kişi derse uykulu başlarsa model bunu onun normali sanabilir.
- **Rastgele bölme tuzağı:** aynı RF, pencereler rastgele bölünürse 0,880, kişiler ayrılırsa 0,691 doğruluk veriyor (ayar aranmadan).
  Aradaki fark modelin yorgunluğu değil kişiyi tanımasından gelir; doğru sayı kişi bazlı olandır. Pencereler yarı yarıya örtüştüğü için rastgele bölme ayrıca aynı saniyeleri iki tarafa da koyar.
- **Göz kırpmanın biçimi denendi, katkı yok** (`yorgunluk/dinamik.py`, 27 Aralık). Yedi yeni ölçüm: göz kapağının kapanma ve açılma
  hızı, genliğin hıza oranı (AVR), yarım saniyeyi aşan kapanmalar, kırpma aralıklarının düzensizliği, göz açıklığının yavaş değişimi,
  başın öne düşmesi. Yedisi de ortam süzgecini geçti (DAiSEE ile ayırma AUC ≤ 0,70). Seçim iç içe yapıldı: her dış katta yalnızca
  eğitim kişileriyle, iç döngüde AUC'yi en az 0,002 artıran ölçüm eklendi. İki katta birer ölçüm (AVR, açılma hızı) seçildi, ikisinde
  hiçbiri. Dış katlarda sonuç değişmedi: ROC-AUC 0,820 → 0,817 (fark %95 aralığı −0,009 / +0,002), doğruluk 0,739 → 0,737.
  Bütün kişilerle yapılan seçim de hiçbirini almadı; canlı model aynı kaldı. Saniyede 15 karede bir kırpma 2–6 kareye düşüyor,
  hız ölçümü bu çözünürlükte kaba kalıyor; yavaş değişim (tek başına AUC 0,777) ise mevcut göz açıklığı sapmasıyla aynı bilgiyi taşıyor.
- **Yüzün tamamından vektör (transfer öğrenme) denendi, canlıya alınmadı** (`yorgunluk/derin_oznitelik.py`, `derin_degerlendir.py`,
  `derin_esik.py`, 27 Aralık). Göz ölçümleri yüzün birkaç noktasına bakar; canlıdaki ifade modeli (CLIP ViT-B/16 + KDEF) ise yüzün
  tamamından 768 sayılık bir vektör çıkarır. RLDD'nin 145 videosunda saniyede bir hizalı yüz okundu (Kaggle, 12 saat). Pencerenin vektörü
  ve kişinin normalinden farkı → ölçekleme → PCA (32) → lojistik regresyon. Dört aday iç içe sınandı; her dış katta yalnızca eğitim
  kişileriyle seçim yapıldı ve dört katın dördünde "mevcut model + yüz vektörü, olasılık ortalaması" seçildi.

  | Model | Doğruluk | ROC-AUC | 1 dk ROC-AUC |
  |---|---|---|---|
  | Mevcut (göz ve baş ölçümleri) | 0,739 | 0,820 | 0,834 |
  | Yalnız yüz vektörü | 0,735 | 0,817 | 0,826 |
  | Mevcut ölçümler + 7 ifade olasılığı | 0,746 | 0,829 | 0,842 |
  | Mevcut + yüz vektörü (iç döngüde seçilen) | 0,760 | 0,847 | 0,859 |

  RLDD'de AUC farkı +0,027 (kişiler yeniden örneklenerek %95 aralık −0,004 / +0,062). Ama canlıya almadan önce eşik sınaması
  DAiSEE'nin aynı 98 kişisinde, yüz vektörleri de hesaplanarak tekrarlandı. Kural sonuçlardan önce yazıldı: yanlış alarmlar eski modelin
  0,65 eşiğindekileri aşmayacak, bu eşikte eski modelden daha çok uykulu yakalanacak.

  | Eşik | Eski: yakalanan / RLDD yanlış alarm / DAiSEE | Yüz vektörlü: yakalanan / RLDD yanlış alarm / DAiSEE |
  |---|---|---|
  | 0,65 | %56 / %7 / %6 | %58 / %7 / **%10** |
  | 0,70 | %52 / %4 / %3 | %53 / %5 / %6 |

  Yüz vektörü yeni ortamda ilgili kişilere daha sık "uykulu" diyor: vektör uykuyla birlikte RLDD'nin çekim koşullarını da öğrenmiş.
  Aynı yanlış alarm düzeyinde (0,70) eski modelden az uykulu yakalıyor (%53 / %56). Canlı model değişmedi.
- **Üç sınıf** (5.552 pencere): doğruluk 0,457, şans 0,333. "Az dikkatli" sınıfı iki uçla da karışıyor; bu yüzden ana
  problem uyanık/uykulu olarak kaldı.

### D. Dikkat: odaklanmış mı, dikkati dağınık mı?

Yüz ifadesi (A) sınıf için dolaylı bir bilgidir; "odaklanmış / dikkati dağınık / uykulu" doğrudan işe yarar. "Uykulu" B modelinden gelir.

1. Veri DAiSEE: ders videosu izleyen kişilerin 10 saniyelik klipleri. **Dikkati dağınık** = etiketi "ilgi çok düşük" veya "düşük" olan klip.
2. MediaPipe saniyede 6 kare ölçer: baş açıları ve 52 yüz kası skoru (bakış yönü dâhil). Video saklanmaz.
3. 64 öznitelik çıkarılır. Başın ve bakışın **mutlak açısı kullanılmaz**: kameranın yüksekliğini anlatır ve başarıyı artırmıyor (0,734 / 0,735).
4. Veri setinin resmî ayrımı: 69 eğitim, 19 doğrulama, 21 test kişisi; ortak kişi yok. Ayar eğitimde, model ve eşik doğrulamada seçilir.
5. Düşük ilgi klipleri az (testte %5). "Hep odaklanmış" diyen model %95 doğruluk alır; bu yüzden ana ölçüt **ROC-AUC**.

**Sonuç (24 Aralık), 21 test kişisi, 1.784 klip:**

| Model | Doğrulama AUC | Test ROC-AUC | Dengeli doğruluk |
|---|---|---|---|
| Hiç öğrenmeyen | 0,500 | 0,500 | 0,500 |
| Naive Bayes | 0,685 | 0,738 | 0,691 |
| Lojistik regresyon | 0,719 | 0,793 | 0,709 |
| KNN | 0,670 | 0,718 | 0,679 |
| Karar ağacı | 0,624 | 0,684 | 0,691 |
| Random Forest | 0,720 | 0,755 | 0,697 |
| SVM (RBF) | 0,704 | 0,758 | 0,686 |
| **Oylama: LR + RF (seçilen)** | **0,731** | **0,797** | **0,710** |

- Seçim doğrulama kümesine göre yapılır. Oylama iki modelin olasılıklarını ortalar; test AUC'si için %95 güven aralığı 0,70–0,86
  (kişiler yeniden örneklenerek). Oylama, tekli modellerin test sonuçları görüldükten sonra eklendi; lojistik regresyona üstünlüğü testte çok küçük.
- **Denenip alınmayan üç geliştirme** (`dikkat/gelisim.py`, 27 Aralık; seçim doğrulama kişilerinde, kişilerin ilk 6 klibi normal için
  ayrıldığı için 1.315 doğrulama klibi). Hiçbiri mevcut modeli geçmedi, teste yalnızca mevcut yapılandırmayla bakıldı (aynı kliplerde 0,801):

  | Deneme | Doğrulama AUC |
  |---|---|
  | **Mevcut: Oylama (LR+RF), 10 sn** | **0,721** |
  | Kişinin kendi normalinden fark (ilk 1 dakika) | 0,706 |
  | Son 30 saniyenin ortalaması | 0,689 |
  | Gradyan artırma (HistGradientBoosting) | 0,691 |

  DAiSEE'de ilgi etiketi her 10 saniyelik klip için ayrı verilir ve komşu kliplerde sık değişir; ortalama almak bu değişimi siliyor.
  Kişinin normalinden fark ise kişiler arasındaki farkı siliyor: bazı kişiler genel olarak daha az ilgili, bu da bilgi taşıyor.
- **Canlı eşik sıkıdır:** testte düşük ilgili kliplerin %34 kadarını yakalar, diğerlerinin %3,9 kadarına yanlış alarm verir. Düşük ilgi
  seyrek olduğu için uyarıların yalnızca %31 kadarı doğrudur. Bu yüzden tek kişiye değil, **sınıfın oranına ve zaman içindeki değişimine** bakılmalıdır.
- **Doğrudan görülen iki neden modelden önce gelir** ve panelde yazılır:
  - *Telefon:* YOLO26x telefonu arar; canlıda son 4 saniyelik taramaların çoğunda görülmesi gerekir. Telefon küçük bir nesne olduğu için
    ekran kartında görüntü ikinci kez, **1280 pikselde** ve yalnızca telefon için taranır. Ayar COCO val2017'de (YOLO'nun eğitimde görmediği
    fotoğraflar; 161 telefonlu, 588 telefonsuz kişi) seçildi: fotoğraflar rastgele ikiye bölündü, girdi boyutu (640/960/1280) ve güven
    eşiği bir yarıda, telefonsuzlarda yanlış alarm %1,5'i geçmeyecek biçimde seçildi; sonuç dokunulmamış öbür yarıda ölçüldü
    (`canli/telefon_testi.py`, `canli/telefon_sec.py`):

    | Ayar | Yakalanan telefonlu kişi | Telefonsuzda yanlış alarm |
    |---|---|---|
    | Eski: 640 piksel, güven 0,35 | %73,4 | %2,5 |
    | **Yeni: 1280 piksel, güven 0,20** | **%84,8** | **%2,1** |

    Yakalamadaki artış %95 güven aralığında +2,4 / +20,7 puan (fotoğraflar yeniden örneklenerek); yanlış alarm farkı anlamlı değil
    (−3,0 / +1,9). Test yarısında 79 telefonlu kişi olduğu için aralık geniş. Kişiler yine 640 pikselde bulunur: 1280'de yakındaki
    büyük kişiler kaçıyor (kişi AP 0,645 → 0,565, sayım hatası 0,28 → 0,45; `sonuclar/canli/yolo_1280.csv`). Ekran kartı yoksa
    ikinci tarama yapılmaz, eski ayar kullanılır.
  - *Başka yöne bakma:* baş, kişinin kendi alışılmış yönünden 25 dereceden fazla dönükse. DAiSEE'deki 7.470 ilgili klibin %0,03 kadarında tetiklenir
    (`dikkat/bas_acisi.py`). Düşük ilgili kliplerde de seyrektir; amacı DAiSEE'de bulunmayan "yana dönme" durumunu yakalamaktır.
- Rastgele bölme 0,757, kişi bazlı bölme 0,735 verir: model kişiyi değil davranışı öğreniyor.
- Mutlak açı çıkarma kararı teste değil eğitim ve doğrulama kişilerine bakılarak verildi; ancak test kümesi ilk öznitelik setiyle bir kez
  ölçülmüştü (RF 0,777, lojistik regresyon 0,788). Sonuç ilk ölçümden iyi değil, benzer.
- "Sıkılma" (0,672), "kafa karışıklığı" (0,625) ve "hayal kırıklığı" (0,637) daha zayıf olduğu için canlıya eklenmedi.
- **Elenen aday:** gerçek sınıf videolarından davranış etiketleri (ResNet50 öznitelikleri + lojistik regresyon). Videolarda yalnızca 3 öğrenci grubu var;
  rastgele bölmede F1 0,689, görülmemiş grupta 0,380 (`dikkat/sinif_denemesi.py`).

**"Uykulu" eşiği 0,65** (`yorgunluk/esik.py`; DAiSEE sütunu, normali yalnızca 1 dakikadan öğrenilen 98 kişi):

| Eşik | Yakalanan uykulu (RLDD, kişi bazlı) | Yanlış alarm (RLDD, uyanık) | "Uykulu" denen ilgili kişi (DAiSEE) |
|---|---|---|---|
| 0,5 | %69 | %19 | %26 |
| 0,55 | %64 | %14 | %17 |
| 0,6 | %60 | %10 | %8 |
| 0,65 | %56 | %7 | %6 |
| 0,7 | %52 | %4 | %3 |
| 0,8 | %39 | %1 | %1 |

Ekrandaki yorgunluk yüzdesi eşikten bağımsız olarak gösterilmeye devam eder.

### C. Sensörlerden kişi sayısı

Sensörler sunumda olmayacağı için model, kişi sayısını **kameraların** ölçtüğü açık bir üniversite verisiyle eğitilir. Görevin tanımı
("kameranın sayımı etiket olarak kullanılır") aynen korunur.

1. Yalnızca `original` ölçümler kullanılır; veri setinin ara değerleri doldurulmuş sürümü kullanılmaz.
2. Öznitelikler: CO₂, 10/20/30 dakikalık değişimi, günün en düşük değerine göre artışı, sıcaklık, nem, ışık, havalandırma ve
   "havalandırmanın attığı CO₂" (kütle dengesi). Hepsi yalnızca geçmişe bakar. Saat ve gün **verilmez**; model ders programını ezberlerdi.
3. 44 günün 9'u en baştan test için ayrılır. Ayarlar kalan 35 günde GridSearchCV + GroupKFold ile seçilir.
4. Doğrusal, polinom, Ridge, Lasso, karar ağacı, RF ve SVR karşılaştırılır; ölçütler MAE, RMSE, R².

**Hedef:** hep medyanı tahmin eden modele göre MAE'de en az %30 iyileşme.

**Sonuç (22 Aralık):** hedef aşıldı. Seçilen model **SVR**.

| Model | Doğrulama MAE | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|
| Hiç öğrenmeyen (medyan) | 5,50 | 6,33 | 13,41 | −0,20 |
| Doğrusal regresyon | 4,13 | 4,23 | 7,83 | 0,59 |
| Polinom (2. derece) | 3,67 | 3,99 | 7,75 | 0,60 |
| Ridge | 4,11 | 4,23 | 7,84 | 0,59 |
| Lasso | 4,05 | 4,28 | 7,97 | 0,58 |
| Karar ağacı | 3,80 | 4,38 | 8,36 | 0,53 |
| Random Forest | 3,48 | 3,81 | 7,56 | 0,62 |
| **SVR** | **3,24** | **3,45** | 7,62 | 0,61 |

- Işık sensörü çıkarılınca RF'nin hatası yalnızca 3,48'den 3,55'e çıkıyor; model "ışık yandı" kısayoluna yaslanmıyor.
- Hiç görmediği bir odada hata artıyor (derslikte 5,89 → 6,35). Yeni bir binada yeniden eğitim gerekir.
- Rastgele bölme aynı modeli olduğundan iyi gösteriyor: MAE 3,08; doğru yöntemle 3,81.
- Mesai saatlerinde SVR'nin hatası 5,8 kişi; gece saatleri boş olduğu için genel ortalamayı düşürüyor. Sunumda ikisi de söylenmeli.
- Derslikte 30'dan fazla kişi varken test hatası ortalama 21,8 kişi ve hep eksik yönde (185 an); 1–10 kişide 3,3. Son 3–6 tahminin ortalaması ya da ortancası, eğitim günlerindeki doğrulamada hatayı azaltmadı (3,22 → 3,34–3,58); bu yüzden eklenmedi.

### E. Sınıf durumu (Hüseyin)

Modelleri ve kuralları Hüseyin hazırladı; burada canlı programa bağlandı ve gerçek veride yeniden ölçüldü
(`sinif_durumu/degerlendir.py`). Veri: CESI dersliği (Fransa), 10 dakikada bir ölçüm. Model ayarları aynen kullanıldı, ayar aranmadı.
Klima ve genel durum modelleri Hüseyin'in eğittiği dosyadır; aşağıdaki sayılar aynı ayarla, her günü dışarıda bırakarak yeniden eğitilen modellerindir.

**Klima açık mı?** (Extra Trees, 13 öznitelik; 3.360 ders saati satırı, 56 gün, klima %12,5'inde açık)

| Yöntem | Doğruluk | Kesinlik | Duyarlılık | F1 | AUC |
|---|---|---|---|---|---|
| Hep "kapalı" diyen | 0,875 | 0 | 0 | 0 | 0,500 |
| Kural: 12'den çok kişi varsa açık | 0,822 | 0,396 | 0,807 | 0,531 | 0,815 |
| Extra Trees, gün bazlı | 0,968 | 0,888 | 0,848 | 0,867 | 0,941 |
| **Extra Trees, gün bazlı, bizim sensör düzeni** | **0,963** | **0,854** | **0,850** | **0,852** | **0,943** |
| Extra Trees, hafta bazlı | 0,958 | 0,897 | 0,748 | 0,816 | 0,916 |
| Extra Trees, rastgele bölme (yanıltıcı) | 0,987 | 0,956 | 0,938 | 0,947 | 0,998 |

- "Bizim düzen": altı sensörün ortalaması yerine pencere tarafındaki tek sensör, DS18B20'nin adımına yuvarlanmış.
- **Sınır 1:** Hüseyin klima kaydını şüpheli bulduğu iki dönemi (7–23 Kasım, Ocak) eğitimden çıkardı. Model o dönemde sınanınca doğruluk
  0,750, kesinlik 0,098: "açık" dediği anların çoğunda kayıt "kapalı". Kayıt mı model mi yanlış, bu veriyle ayırt edilemiyor.
- **Sınır 2:** modelin kararında en ağır öznitelik kişi sayısıdır (önem 0,50) ve veri tek binadandır. Bizim sınıfta başarısı ölçülmedi.

**Sıcaklık sensörü sağlam mı?** (One-Class SVM, nu = 0,01; gün bazlı)

Özgün model 0,01 °C adımlı sensörlerle eğitildi. DHT11 0,1–1 °C adımla okuduğu için olduğu gibi bağlanınca sağlam sensöre arızalı diyordu.
Aynı yöntem aynı gerçek ölçümlerin bizim sensörlerin adımına yuvarlanmış hâliyle yeniden eğitildi (`ariza_uyarla.py`), en hassas sensör
(Sol DS18B20) ana sensör yapıldı ve "1 saattir aynı değer" kuralı ancak yedek sensör en az 1,5 °C oynadıysa geçerli sayıldı.

| Model | Yedek sensörün adımı | Yanlış alarm (ders saati) | Koridor sensörünü yakalama (ders saati) |
|---|---|---|---|
| Özgün | 0,01 °C | %1,4 | %45 |
| Özgün | 1 °C | %31,3 | %67 |
| **Uyarlanmış** | 0,1 °C | **%0,4** | %38 |
| **Uyarlanmış** | 1 °C | **%0,9** | %38 |

- Gerçek arıza kaydı yok ve yapay arıza üretilmedi. "Koridor": sınıf sensörünün yerine koridordaki gerçek sensör konur; başka bir yeri ölçen
  sensör gibidir. Oran 10 dakikalık adım başınadır. Koridorun sıcaklığı sınıfınkine yakınken fark edilemez.
- Uyarlama seçenekleri bu tabloya bakılarak seçildi; sonuç biraz iyimser olabilir.
- Yedeklerden biri koparsa ayrı eğitilmiş tek yedekli model kullanılır (yakalama %21–25, `sonuclar/sinif_durumu/ariza.csv`).

**Genel durum** (K-means, 5 öznitelik): 7 küme; silhouette 0,329. En yüksek değer 4 kümede (0,340); fark küçük, 7 küme adlandırılabildiği için
kullanıldı. Kümeler belirgin ayrılmıyor: adlar kesin sınır değil, kaba özettir. Tohum değişince kümeler aynı kalıyor (ARI 0,99).

**Canlıya bağlama.** `sinif_durumu/sinif_servis.py` düğümlerin MQTT mesajlarını dinler, 10 dakikalık ortalamaları kurar, sonucu 30 saniyede bir
AeroClass uygulamasına yazar. scikit-learn dosyası sürüme bağlı olduğu ve açılırken kod çalıştırabildiği için modeller düz sayı dizilerine
çevrildi; 20.000 noktada özgün modelle fark yok (klima olasılığında en çok 8×10⁻¹⁶). Sensör arızalıysa klima ve genel durum söylenmez.

### Canlı çalışma

```
Tapo C200 → YOLO26 (kişi) ─→ kisi_kamera
                 └→ baş bölgesi → MediaPipe ─┬→ duygu modeli (A)
                                             ├→ 30 sn öznitelik → yorgunluk modeli (B) ─┐
                                             └→ 10 sn öznitelik → dikkat modeli (D) ────┴→ odaklanmış / dağınık / uykulu
                        hepsi → dakikalık satır (görüntü kaydedilmez)

C modeli canlı sensörle çalışmaz; sunumda ortam senaryolarıyla ve test günlerinin gerçek kayıtlarıyla gösterilir.
```

Sonuçlar tarayıcı panelinde gösterilir (`canli/panel.py`, `canli/arayuz/`). Panel yalnızca bu bilgisayardan açılır; "Yüzleri gizle" ile sunumda yüzler mozaiklenir.
Yüzler aynı anda ölçülür: 4 çekirdekli işlemcide 8 yüz için kare başına 89 ms yerine 36 ms.

**AeroClass uygulamasında:** `--aeroclass <vision/.env>` ile program aynı özeti (kişi, yüzü okunan, durum payları, altı ifade,
yorgunluk) iki saniyede bir AeroClass'ın EMQX broker'ına yazar; uygulamadaki **Kamera analizi** ekranı bilgisayardaki panelin
sağ sütununu gösterir (`canli/aeroclass.py`). Buluta yalnızca sınıfın sayısal özeti çıkar; kişi bazlı sonuç, görüntü ve yüz
gönderilmez. Canlı görüntü telefona AeroClass kişi sayım servisindeki gibi yalnızca yerel ağdan ve erişim anahtarıyla gider.

**Kamera sınırı:** hesapla, 48 piksellik bir yüz en fazla **yaklaşık 4–5 metreden** elde edilir (75° görüş açısı ya da 4 mm mercek ve
1080p ile). Kişi sayımı tüm sınıfta, duygu ve yorgunluk yalnızca ön sıralarda çalışır. `kapsama` sütunu bunu açıkça gösterir.
Sunum için kamera ilk sıralara yakın konmalıdır.

### Sistem doğrulaması

Model tabloları, modellerin hiç görmediği kişilerde genelleme başarısını ölçer. Bu sayılar veri setlerinin kendi tavanıyla sınırlıdır:
RAF-DB'de yayımlanmış en iyi sonuçlar %92–93, RLDD'de insanlar bile üç sınıfta %60'ın altında. %95 bildiren çalışmalar çoğunlukla aynı
kişiyi hem eğitimde hem testte kullanır (bizde bu hata %88 yorgunluk doğruluğu verirdi, bkz. B). Bu yüzden ikinci bir soru ayrıca ölçülür:
**panel, kişinin kendi kaydında, yönergeyle yapılan olayları yakalıyor mu?**

- `canli/sistem_testi.py kaydet`: yaklaşık 11 dakikalık kayıt. Ekranda sırayla yönerge çıkar, olay başında ve sonunda bip sesi duyulur.
  İlk 2 dakika normal oturuştur (kişinin normali öğrenilir). Sonra sabit tohumla karıştırılmış 21 olay ve en sonda 1 dakikalık uykulu davranış:
  göz kapama (4 sn ×5), telefona bakma (12 sn ×3), başı sağa/sola çevirme (10 sn ×4), gülümseme ve şaşırma (6 sn ×3'er), kadrajdan çıkma (10 sn ×2).
  Her olayın başlangıç ve bitiş anı yönerge ekrana geldiği anda yazılır; sonradan elle etiket yoktur.
- `canli/sistem_testi.py degerlendir`: kayıt, canlı programın aynı `Analiz` sınıfından, kayıttaki zamanlarla geçirilir.
  Olay, kararın dayandığı süre kadar gecikme payıyla aranır (telefon ve baş yönü 4 sn, ifade 3 sn, uykululuk 30 sn).
  Olaylar arasındaki normal oturuşta yanlış alarm oranları ve kişi sayısının doğruluğu da hesaplanır.
- Kayıtlar yalnızca test içindir, hiçbir modelin eğitimine girmez; videolar `veri/` altında kalır ve depoya konmaz. Sonuçlar
  `sonuclar/canli/sistem_testi*.csv`. Her ekip üyesinin kaydı ayrı değerlendirilir, sonuçlar birleştirilir.

---

## 7. Takvim

Sıra, uzun süren ve başkasını bekleten işler önce gelecek şekilde kuruldu.

| Zaman | İş | Bitti sayılması için |
|---|---|---|
| **22 Ara gece** | C tamamlanır. A'nın geleneksel modelleri eğitilir. RLDD ölçümü gece çalışmaya bırakılır | C tablosu dolu; ölçüm sürüyor |
| **23 Ara** | A: CNN ve transfer eğitimleri Kaggle GPU'sunda. Canlı kamera hattı yazılır | 8 sütunlu tablo dolu |
| **24 Ara** öğlene kadar | B: pencereler, 6 model, kişi bazlı test | Hata matrisi, ROC, öznitelik önemi |
| **24 Ara** öğleden sonra | FER2013 sınavı, model seçimi, C200 ile ilk canlı deneme | Üç metrede ifade ve yorgunluk okunuyor |
| **25 Ara** öğlene kadar | Canlı birleştirme, C200 ile sınıf denemesi, YOLO karşılaştırması | 10 dakika kesintisiz çalışma |
| **25 Ara** öğleden sonra | Model kartları, sunum görselleri, ekibe veri teslimi | Emine ve Hüseyin dosyayı okuyabiliyor |

**Zaman yetmezse atılacaklar, sırayla:** LSTM → üç sınıflı yorgunluk → Xception → FER2013 sınavı.
**Atılmayacaklar:** kişi/gün bazlı test, hiç öğrenmeyen model kıyası, 6. hafta tablosu.

### Klasör düzeni

```
aeroclass-ml/
├─ duygu/        A: hazırlık, geleneksel, CNN, transfer
├─ yorgunluk/    B: öznitelik çıkarma, modeller
├─ kisi_sayisi/  C: temizlik, regresyon, UCI kıyası
├─ dikkat/       D: ölçüm, öznitelikler, modeller
├─ sinif_durumu/ E: klima, sensör arızası, kümeleme (Hüseyin) ve canlı servisi
├─ canli/        kamera + duygu, yorgunluk ve dikkat modelleri
├─ sonuclar/     tablolar ve grafikler
└─ docs/         plan, veri kaynakları, model kartları, etik
```

---

## 8. Etik ve sorumluluk

- Yüz görüntüsü **diske yazılmaz**, kimlik tanınmaz, kişi bazlı sonuç gösterilmez; yalnızca sınıf ortalaması saklanır.
- Tek istisna sistem doğrulamasıdır: kişi kendi kaydını kendisi başlatır, video yalnızca o bilgisayarda (`veri/`, depo dışında) kalır,
  değerlendirmeden sonra silinebilir; saklanan sonuç yalnızca sayıdır.
- Kamera karşısındaki herkesten yazılı açık rıza alınır (KVKK).
- AB Yapay Zekâ Yasası, md. 5(1)(f), eğitim kurumlarında duygu çıkarımını tıbbi ve güvenlik istisnaları dışında yasaklar. Proje AB'de değil ve ders
  çalışmasıdır, ancak bu sınır sunumda açıkça söylenmelidir.
- Model **yüz ifadesini** sınıflandırır; kişinin gerçekte ne hissettiğini bilemez.

---

## 9. Riskler

| Risk | Önlem |
|---|---|
| "Sensörünüz yok, C nasıl çalışıyor?" sorusu | Veri gerçek bir üniversite dersliğinden, etiket kameradan; test günlerinde gerçek kayıtla gösterilir |
| RLDD'nin işlenmesi uzun sürer | Önce 2 videoda süre ölçülür; gerekirse her videonun ilk 5 dakikası alınır; son çare YawDD |
| Model canlıda zayıf kalır | Renkli veri, C200 ile mesafe denemesi; sonuç neyse o raporlanır |
| Kamera aynı anda iki programa akış vermez | 25 Aralık'tan önce denenir; gerekirse AeroClass sayım servisi o sırada durdurulur |

## 10. Kaynaklar

- [UTA-RLDD proje sayfası](https://sites.google.com/view/utarldd/home) · [Makale (Ghoddoosian ve ark., 2019)](https://arxiv.org/pdf/1904.07312)
- [RAF-DB (Kaggle)](https://www.kaggle.com/datasets/shuvoalok/raf-db-dataset) · [FER2013 (Kaggle)](https://www.kaggle.com/datasets/msambare/fer2013) · [YawDD (Kaggle)](https://www.kaggle.com/datasets/enider/yawdd-dataset)
- [UTA-RLDD (Kaggle)](https://www.kaggle.com/datasets/rishab260/uta-reallife-drowsiness-dataset) · [DDD (Kaggle)](https://www.kaggle.com/datasets/ismailnasri20/driver-drowsiness-dataset-ddd)
- [UCI Room Occupancy Estimation](https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation) · [SDU bina verisi](https://doi.org/10.6084/m9.figshare.9959417) · [makalesi](https://www.nature.com/articles/s41597-019-0274-4)
- [RAF-DB üzerinde ResNet50 örneği](https://usman-khan707.github.io/project-pages/3-Explainable%20Facial%20Emotion.html)
- [YOLO26 sonuçları](https://github.com/ultralytics/ultralytics) · [Tapo C200 özellikleri](https://www.tp-link.com/en/products/details/Tapo-C200.html)
- [AB Yapay Zekâ Yasası, md. 5](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-5)

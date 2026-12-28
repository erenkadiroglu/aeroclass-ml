# AeroClass ML: Sınıftaki insanların durumu

BİL 415 Makine Öğrenmesi dersi projesi. "İnsanlar ne durumda?" bölümü: **Eren KADİROĞLU** · "Sınıf ne durumda?" bölümü (klima, sensör arızası, kümeleme): **Hüseyin**

| Bölüm | Soru | Veri (tamamı gerçek) | Yöntem |
|---|---|---|---|
| [`duygu/`](duygu) | Yüz ifadesi ne? | RAF-DB, KDEF, ExpW | HOG + LR/KNN/RF/SVM, sıfırdan CNN, VGG19, ResNet50, Xception, ConvNeXt, EfficientNetV2, Swin-B, CLIP ViT-B/L, SigLIP 2, DFN CLIP |
| [`yorgunluk/`](yorgunluk) | Uyanık mı, uykulu mu? | UTA-RLDD | Yüz noktaları + NB/LR/KNN/karar ağacı/RF/SVM/oylama |
| [`dikkat/`](dikkat) | Odaklanmış mı, dikkati dağınık mı? | DAiSEE | Baş/göz hareketi + NB/LR/KNN/karar ağacı/RF/SVM/oylama |
| [`kisi_sayisi/`](kisi_sayisi) | Sensörler kaç kişi diyor? | SDU üniversite binası; etiket: kamera sayımı | Doğrusal/polinom/Ridge/Lasso/karar ağacı/RF/SVR |
| [`sinif_durumu/`](sinif_durumu) (Hüseyin) | Klima açık mı, sıcaklık sensörü sağlam mı, sınıf genel olarak ne durumda? | CESI dersliği (Fransa) | Extra Trees, One-Class SVM, K-means |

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
python sinif_durumu/degerlendir.py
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

CNN ve transfer eğitimi GPU ister ve Kaggle'da yapılır: [`kaggle/duygu_derin.ipynb`](kaggle/duygu_derin.ipynb); RAF-DB + KDEF eğitimi: [`kaggle/duygu_kdef.ipynb`](kaggle/duygu_kdef.ipynb); ExpW yüzleri eklenerek: [`kaggle/duygu_expw.ipynb`](kaggle/duygu_expw.ipynb). Uzaktaki küçük yüzler için küçültmeyle eğitim ve yüz boyutu ölçümü: [`kaggle/duygu_kucuk.ipynb`](kaggle/duygu_kucuk.ipynb), [`kaggle/duygu_kucuk_olcum.ipynb`](kaggle/duygu_kucuk_olcum.ipynb); canlıdaki grup sonra yalnız doğrulamayla seçilir: `python duygu/cozunurluk.py --sec clip_vit_l_kdef clip_vit_kdef clip_vit_l_kdef_expw clip_vit_l_kdef_kucuk clip_vit_kdef_kucuk`. Panelde gösterilen altı ifadenin (korkmuş, şaşkınla birlikte) doğruluğu: `python duygu/gruplar.py`. Poz verilmiş yüzlerde dış test: `python duygu/kdef_test.py --modeller clip_vit_l clip_vit_l_kdef+clip_vit_kdef clip_vit_l_kdef+clip_vit_l_kdef_expw+clip_vit_kdef`.

Yorgunluk için yüz vektörü denemesi (canlıya alınmadı, gerekçesi `docs/PLAN.md`'de): vektörler Kaggle'da çıkarılır, [`kaggle/yorgunluk_derin.ipynb`](kaggle/yorgunluk_derin.ipynb); sonra `python yorgunluk/derin_degerlendir.py --olcum veri/rldd_olcum --derin veri/rldd_derin` ve `python yorgunluk/derin_esik.py --olcum veri/rldd_olcum --derin veri/rldd_derin`.

## Sunum: canlı kamera + ortam senaryosu

İnsanlar canlı kameradan, sınıfın ortamı `senaryolar/` klasöründeki dosyalardan gelir. Kamera programı açıkken senaryo
**Canlı** sekmesinde görüntünün altında görünür; modeller ortamı, kameranın saydığı kişiyle birlikte yorumlar. Kamerasız
hazırlık için yeterli kurulum ve komut:

```bash
pip install -r requirements-senaryo.txt
```
```bash
python senaryo/panel_ac.py
```

Senaryo yazma ve yeni bölüm (`senaryo/ek_*.py`) ekleme: [docs/SENARYO.md](docs/SENARYO.md). Senaryolar elle yazılan
girdilerdir; eğitime ve başarı ölçümüne katılmaz.

## Canlı kamera

```bash
python canli/calistir.py --kaynak 0
```

Kişi bulma modeli YOLO26x'tir; YOLOv8, YOLO11, YOLO26 ve RT-DETR aynı COCO fotoğraflarında karşılaştırılarak seçildi
(`canli/yolo_karsilastir.py`, sonuç `sonuclar/canli/yolo.csv`). İlk çalıştırmada kendiliğinden indirilir.
Ekran kartında telefon ayrıca 1280 pikselde aranır; ayar COCO'nun ayrı yarısında seçildi (`canli/telefon_testi.py --boyut 1280`,
`canli/telefon_sec.py`, sonuç `sonuclar/dikkat/telefon_secim.csv`). İfade modelleri ekran kartında yarım duyarlıkla (FP16) çalışır;
ilk açılışta FP16 kopyaları bir kez yazılır.

Sistem doğrulaması (panel, kişinin kendi kaydında yönergeyle yapılan olayları yakalıyor mu?):

```bash
python canli/sistem_testi.py kaydet --ad kisi1
python canli/sistem_testi.py degerlendir veri/sistem_testi/kisi1_*.mp4
```

Sonuçlar tarayıcıda kendiliğinden açılan panelde görünür (`http://127.0.0.1:8765`). Panel yalnızca bu bilgisayardan açılır ve internet istemez:

- **Canlı:** görüntü, kişi başına durum ve nedeni, sınıf özeti, yüz ifadeleri ve ders boyunca değişim. "Yüzleri gizle" düğmesi yüzleri mozaikler.
- **Senaryolar:** sınıf ortamı senaryosu, modellerin yorumu, uyarılar ve çalışmayan modellerin nedeni.
- **Sensörden kişi sayısı:** test günlerinde kamera sayımı ile sensör tahmini.
- **Modeller:** bütün modellerin sonuçları, `sonuclar/` klasöründen okunur.

Program ilk bir dakikada kişinin normalini öğrenir; "uykulu" kararı ondan sonra verilir. Telefonla ilgilenme ve başını çevirme doğrudan görülür.
Işık yetersizse panel bunu yazar ve uykululuk söylemez.

Sade pencere için `--goster` eklenir. Panel yazı tipleri (Hanken Grotesk, Saira Condensed) SIL Open Font License ile dağıtılır.

Tapo C200 için `TAPO_URL` ortam değişkeni kullanılır (biçimi dosyanın başında). Şifre koda veya depoya yazılmaz.
Dakikalık sonuçlar `veri/canli/dakika.csv` dosyasına yalnızca sayı olarak yazılır.

### AeroClass mobil uygulamasında

Program aynı sonuçları AeroClass uygulamasının **Kamera analizi** ekranına da gönderir. AeroClass kişi sayım servisinin
`.env` dosyası verilir; broker (EMQX Cloud) adresi, kullanıcı ve şifre oradan okunur, ikinci bir yere yazılmaz:

```bash
python canli/calistir.py --aeroclass D:\AeroClass-main\vision\.env
```

- Kamera o dosyadaki `RTSP_URL`'dir (Tapo C200). Program her zaman 1080p ana akışı (`stream1`) çeker; yüzler uzaktan
  ancak bu çözünürlükte okunur. Kişi sayım servisi `stream2` ile çalışabilir, böylece Wi-Fi'den iki 1080p akış geçmez.
  Bilgisayarın kendi kamerasıyla denemek için `--kaynak 0` eklenir.

- Broker'a iki saniyede bir yalnızca sınıfın özeti gider: kişi sayısı, yüzü okunan, durum payları, altı ifade ve ortalama
  yorgunluk (`aeroclass/sinif-101/analysis`). Kimin hangi durumda olduğu, görüntü ya da yüz gönderilmez.
- Canlı görüntü buluta gitmez: telefon kamerayla aynı ağdaysa (ör. dizüstünün etkin noktası) görüntüyü bu bilgisayardan
  (port 8091), her açılışta değişen bir anahtarla çeker. Adres kendiliğinden kameranın ağından seçilir; servisin
  `.env`'inde `PREVIEW_URL` yazılıysa o bilgisayar adresi kullanılır. İlk çalıştırmada Windows Güvenlik Duvarı sorarsa "Özel ağlar"a izin verilir.
  Görüntü göndermemek için `--aeroclass-port 0`.
- Panelde açık olan ortam senaryosunun sonucu da uygulamada "Senaryo" etiketiyle görünür (uygulama 1.12.0 ve sonrası).
- Biçim AeroClass deposunda `docs/MQTT_SOZLESMESI.md` ("Kamera analizi"); kod `canli/aeroclass.py`.

### Sınıf durumu (sensörlerden)

`--aeroclass` ile başlayınca, `modeller/sinif_durumu.npz` varsa, Hüseyin'in üç modeli de çalışır: AeroClass düğümlerinin
son 70 dakikası, kameranın kişi sayısı ve dış havadan klima, sıcaklık sensörü ve genel durum. Sonuç panelin **Klima ve
sınıf durumu** sekmesinde ve AeroClass uygulamasının **Analiz** ekranında görünür. Sensör yoksa canlı bölüm bunu yazar;
sekmenin altında gerçek CESI günleri oynatılır.

- Dış hava için `vision/.env` dosyasına `SINIF_KONUM=enlem,boylam` yazılır; Open-Meteo'ya 0,1 dereceye yuvarlanarak gider.
- Geçmiş, AeroClass kayıt servisinin veritabanından yalnızca okunur; program yeniden başlayınca 70 dakika beklenmez.
- DHT11'lerin kalıcı sapması ilk 6 saatlik ortak ölçümden kendiliğinden bulunur ve `veri/canli/sinif_kalibrasyon.json`
  dosyasına yazılır. Sensör yeri değişirse yenilenir:

```bash
python sinif_durumu/sinif_servis.py --aeroclass D:\AeroClass-main\vision\.env --kalibre
```

Model dosyasını yeniden üretmek için önce Hüseyin'in kaydı dönüştürülür (scikit-learn 1.9.1 gerekir), sonra arıza
modeli bizim sensörlere uyarlanır:

```bash
python sinif_durumu/donustur.py aeroclass_modeller.joblib
```
```bash
python sinif_durumu/ariza_uyarla.py
```

## Lisans

AGPL-3.0. Veri setleri bu depoda bulunmaz; her birinin kendi koşulları geçerlidir.

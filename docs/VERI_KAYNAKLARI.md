# Veri kaynakları

Hiçbir veri seti depoya konmaz. Aşağıdaki adreslerden indirilip `veri/` klasörüne açılır.

| Veri | İçerik | Adres | Lisans | Klasör |
|---|---|---|---|---|
| **SDU bina verisi** | 1 derslik + 2 çalışma alanı, 44 iş günü, dakikalık kamera sayımı; CO₂, sıcaklık, nem, ışık, havalandırma | [figshare 9959417](https://doi.org/10.6084/m9.figshare.9959417) | CC0 | `veri/sdu/` |
| **RAF-DB** | 15.339 yüz fotoğrafı, 7 ifade, resmî eğitim/test ayrımı | [Kaggle](https://www.kaggle.com/datasets/shuvoalok/raf-db-dataset) | Akademik kullanım (asıl sahibinin koşulu) | `veri/rafdb/` |
| **KDEF** | 70 kişinin stüdyoda poz verdiği 7 ifade, 2 oturum, 3 açı; 2.938 fotoğraf. Kişiye göre bölünür (`duygu/kdef.py`) | [Kaggle](https://www.kaggle.com/datasets/chenrich/kdef-database) · [Karolinska](https://kdef.se) | Akademik kullanım; yüz fotoğrafları yayımlanmaz | `veri/kdef/` |
| **ExpW** | İnternetten toplanmış 91.793 yüz, 7 ifade. Yalnızca eğitimde; her sınıftan en çok 4.000 yüz, RAF-DB / KDEF doğrulama-test kopyaları atılır (`duygu/expw.py`) | [Kaggle](https://www.kaggle.com/datasets/shahzadabbas/expression-in-the-wild-expw-dataset) · [proje sayfası](https://mmlab.ie.cuhk.edu.hk/projects/socialrelation/index.html) | Yalnızca ticari olmayan araştırma; yüz fotoğrafları yayımlanmaz | `veri/expw_hizali/` |
| **UTA-RLDD** | Kaggle kopyası: 48 kişi, 145 video, 4 kat (aslı 60 kişi, 5 kat). Uyanık / az dikkatli / uykulu | [Kaggle](https://www.kaggle.com/datasets/rishab260/uta-reallife-drowsiness-dataset) · [proje sayfası](https://sites.google.com/view/utarldd/home) | Kaggle'da CC0 yazıyor; makaleye atıf istenir | `veri/rldd_olcum/` (yalnızca sayısal ölçümler) |
| **DAiSEE** | Ders videosu izleyen 109 etiketli kişi, 8.571 klip (10 sn); ilgi, sıkılma, kafa karışıklığı, hayal kırıklığı; resmî kişi bazlı ayrım | [Kaggle](https://www.kaggle.com/datasets/olgaparfenova/daisee) · [proje sayfası](https://people.iith.ac.in/vineethnb/resources/daisee/index.html) | Yalnızca araştırma kullanımı | `veri/daisee/` (yalnızca sayısal ölçümler) |
| **Classroom Student Engagement** | 11 sınıf videosundan 481 kare, 8 davranış. **Elendi:** yalnızca 3 öğrenci grubu | [Kaggle](https://www.kaggle.com/datasets/mustafaxgm/classroom-student-engagement-dataset) | CC BY-NC 4.0 | `veri/dikkat/` |
| **CESI dersliği** | Fransa'da 1 derslik, 26 Eylül 2022 – 20 Ocak 2023, 10 dakikada bir 16.700 ölçüm; 6 sıcaklık/nem sensörü, dış hava, 0–31 kişi, klima panelinden açık/kapalı | [Zenodo 10000490](https://doi.org/10.5281/zenodo.10000490) | CC BY 4.0 | `veri/cesi/ham.xlsx` |
| **UCI 864** | 1 oda, 7 gün, 0–3 kişi, elle sayım | [UCI](https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation) | CC BY 4.0 | Bölme yöntemi deneyi |

**Neden SDU verisinin `original` sürümü?** Pakette ara değerleri doldurulmuş ikinci bir sürüm (`filleddata`) da var.
Doldurulmuş değerler gerçek ölçüm olmadığı için kullanılmadı.

Canlıda dış hava [Open-Meteo](https://open-meteo.com)'dan alınır (CC BY 4.0).

## Atıflar

- Soufi (2023). *Indoor Air Temperature and Occupant Behavior in Classroom of higher education building in Mediterranean climate.* Zenodo. https://doi.org/10.5281/zenodo.10000490
- Schwee ve ark. (2019). *Room-level occupant counts and environmental quality from heterogeneous sensing modalities in a smart building.* Scientific Data 6. https://doi.org/10.1038/s41597-019-0274-4
- Li, Deng, Du (2017). *Reliable Crowdsourcing and Deep Locality-Preserving Learning for Expression Recognition in the Wild.* CVPR.
- Lundqvist, Flykt, Öhman (1998). *The Karolinska Directed Emotional Faces – KDEF.* Karolinska Institutet, ISBN 91-630-7164-9.
- Zhang, Luo, Loy, Tang (2018). *From Facial Expression Recognition to Interpersonal Relation Prediction.* IJCV 126, 550–569. https://arxiv.org/abs/1609.06426
- Ghoddoosian, Galib, Athitsos (2019). *A Realistic Dataset and Baseline Temporal Model for Early Drowsiness Detection.* CVPR Workshops. https://arxiv.org/abs/1904.07312
- Gupta, D'Cunha, Awasthi, Balasubramanian (2016). *DAiSEE: Towards User Engagement Recognition in the Wild.* https://arxiv.org/abs/1609.01885
- Singh, Chaudhari (2018). *Room Occupancy Estimation.* UCI. https://doi.org/10.24432/C5P605

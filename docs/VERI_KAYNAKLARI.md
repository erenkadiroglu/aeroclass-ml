# Veri kaynakları

Hiçbir veri seti depoya konmaz. Aşağıdaki adreslerden indirilip `veri/` klasörüne açılır.

| Veri | İçerik | Adres | Lisans | Klasör |
|---|---|---|---|---|
| **SDU bina verisi** | 1 derslik + 2 çalışma alanı, 44 iş günü, dakikalık kamera sayımı; CO₂, sıcaklık, nem, ışık, havalandırma | [figshare 9959417](https://doi.org/10.6084/m9.figshare.9959417) | CC0 | `veri/sdu/` |
| **RAF-DB** | 15.339 yüz fotoğrafı, 7 ifade, resmî eğitim/test ayrımı | [Kaggle](https://www.kaggle.com/datasets/shuvoalok/raf-db-dataset) | Akademik kullanım (asıl sahibinin koşulu) | `veri/rafdb/` |
| **UTA-RLDD** | Kaggle kopyası: 48 kişi, 145 video, 4 kat (aslı 60 kişi, 5 kat). Uyanık / az dikkatli / uykulu | [Kaggle](https://www.kaggle.com/datasets/rishab260/uta-reallife-drowsiness-dataset) · [proje sayfası](https://sites.google.com/view/utarldd/home) | Kaggle'da CC0 yazıyor; makaleye atıf istenir | `veri/rldd_olcum/` (yalnızca sayısal ölçümler) |
| **UCI 864** | 1 oda, 7 gün, 0–3 kişi, elle sayım | [UCI](https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation) | CC BY 4.0 | Bölme yöntemi deneyi |

**Neden SDU verisinin `original` sürümü?** Pakette ara değerleri doldurulmuş ikinci bir sürüm (`filleddata`) da var.
Doldurulmuş değerler gerçek ölçüm olmadığı için kullanılmadı.

## Atıflar

- Schwee ve ark. (2019). *Room-level occupant counts and environmental quality from heterogeneous sensing modalities in a smart building.* Scientific Data 6. https://doi.org/10.1038/s41597-019-0274-4
- Li, Deng, Du (2017). *Reliable Crowdsourcing and Deep Locality-Preserving Learning for Expression Recognition in the Wild.* CVPR.
- Ghoddoosian, Galib, Athitsos (2019). *A Realistic Dataset and Baseline Temporal Model for Early Drowsiness Detection.* CVPR Workshops. https://arxiv.org/abs/1904.07312
- Singh, Chaudhari (2018). *Room Occupancy Estimation.* UCI. https://doi.org/10.24432/C5P605

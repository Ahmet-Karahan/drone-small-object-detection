# Drone Görüntülerinde Küçük Nesne Tespiti: YOLOv8 + SAHI + Fine-Tuning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ahmet-Karahan/drone-small-object-detection/blob/main/kucuk_nesne_tespiti.ipynb)

Drone görüntülerinde insanlar ve araçlar çoğu zaman birkaç piksellik nesnelerdir, bu yüzden hazır nesne tespit modelleri onların çoğunu kaçırır. Bu projede küçük nesneleri yakalamak için iki yöntemi tek tek ve birlikte denedim:

- **SAHI (Slicing Aided Hyper Inference):** Görüntüyü 512×512'lik örtüşen parçalara bölüp her parçada ayrı tespit yapmak
- **Fine-tuning:** YOLOv8s'i drone görüntülerinden oluşan VisDrone veri setiyle 20 epoch eğitmek

İki yöntem birlikte kullanıldığında doğru bulunan nesne sayısı **153'ten 436'ya** çıktı (yakalama oranı %24 → %69).

![Dört yöntemin karşılaştırması](sonuclar/dort_yontem_09.jpg)

## Sonuçlar

VisDrone2019-DET val setinden rastgele seçilen 15 görüntü, 635 etiketli nesne. Doğru tespit ölçütü: IoU ≥ 0,5, güven eşiği 0,3. Süreler Colab T4 GPU'da ölçüldü.

| Yöntem | Doğru bulunan | Yakalama (recall) | İsabet (precision) | Süre / görüntü |
|---|---|---|---|---|
| Hazır YOLOv8 | 153 / 635 | %24 | %85 | 0,021 sn |
| Hazır YOLOv8 + SAHI | 269 / 635 | %42 | %73 | 0,152 sn |
| VisDrone eğitimli YOLOv8 | 324 / 635 | %51 | %87 | 0,015 sn |
| **VisDrone eğitimli YOLOv8 + SAHI** | **436 / 635** | **%69** | %71 | 0,140 sn |

### İnsan ve araç ayrımı

Bu tabloda tespitin doğru sayılması için sınıfın da doğru olması gerekiyor.

| Yöntem | İnsan | Araç |
|---|---|---|
| Hazır YOLOv8 | 13/196 (%7) | 138/439 (%31) |
| Hazır YOLOv8 + SAHI | 44/196 (%22) | 225/439 (%51) |
| VisDrone eğitimli YOLOv8 | 55/196 (%28) | 266/439 (%61) |
| **VisDrone eğitimli YOLOv8 + SAHI** | **99/196 (%51)** | **336/439 (%77)** |

### Çıkarımlar

- **En çok kaybedilen sınıf insanlar.** Hazır model insanların yalnızca %7'sini bulabildi. Drone açısından bir insan birkaç piksellik bir noktadan ibaret.
- **Fine-tuning, SAHI'den daha büyük kazanç sağladı** (%24 → %51 ile %24 → %42). Üstelik eğitilmiş model hazır modelden daha hızlı ve isabetli.
- **İkisi birbirini tamamlıyor.** Birlikte kullanıldıklarında en yüksek yakalama oranına ulaşılıyor.
- **SAHI'nin bedeli var:** Görüntü başına 7-9 kat daha yavaş ve isabet oranı %87'den %71'e düşüyor. Parçaların kenarlarında aynı nesne birden fazla kez ya da yanlış kutuyla bulunabiliyor.

### Örnek görüntüler

**Kavşak:** Standart YOLOv8 96 nesneden 18'ini, SAHI 49'unu doğru buluyor.

![Kavşak karşılaştırması](sonuclar/karsilastirma_04.jpg)

**Dört yöntem, insan (turuncu) ve araç (mavi) ayrımıyla:**

![Kavşak, dört yöntem](sonuclar/dort_yontem_04.jpg)

## Eğitilmiş model

`model/best.pt`: VisDrone2019-DET train setiyle eğitilmiş YOLOv8s (20 epoch, imgsz 640, batch 16, Colab T4).
Val setinin tamamında (548 görüntü): **mAP50 0,366 · mAP50-95 0,210**.

## Çalıştırma

1. Yukarıdaki **Open in Colab** butonuna tıklayın.
2. Çalışma zamanı → Çalışma zamanı türünü değiştir → **T4 GPU**
3. Hücreleri sırayla çalıştırın.

Varsayılan olarak (`EGIT = False`) repodaki eğitilmiş model kullanılır ve defter birkaç dakikada biter. Modeli kendiniz eğitmek isterseniz Adım 7'de `EGIT = True` yapın (T4'te yaklaşık 1 saat sürer).

Kullanılan kütüphaneler: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), [SAHI](https://github.com/obss/sahi), OpenCV, Matplotlib, pandas.

## Proje yapısı

```
├── kucuk_nesne_tespiti.ipynb   # Tüm adımlar: veri, tespit, eğitim, değerlendirme, görseller
├── model/best.pt               # VisDrone ile eğitilmiş YOLOv8s
└── sonuclar/                   # Tablolar ve karşılaştırma görselleri
```

## Sınırlamalar

- Değerlendirme 15 görüntü üzerinde yapıldı. Sonuçlar yöntemler arasındaki farkı net gösteriyor, ancak kesin rakamlar için val setinin tamamında değerlendirme yapılmalı.
- Tricycle ve awning-tricycle sınıfları, hazır modelin (COCO) karşılığı olmadığı için değerlendirme dışı bırakıldı.

## Veri seti

**VisDrone2019-DET**, AISKYEYE ekibi, Tianjin Üniversitesi. Lisans: CC BY-NC-SA 3.0.
Zhu, P. ve ark., *Detection and Tracking Meet Drones Challenge*, IEEE TPAMI, 2021.

---

## English summary

Small object detection on drone imagery (VisDrone2019-DET) comparing four approaches: pretrained YOLOv8s, YOLOv8s + SAHI sliced inference, YOLOv8s fine-tuned on VisDrone (20 epochs) and fine-tuned YOLOv8s + SAHI. On 15 randomly sampled validation images (635 labeled objects, IoU ≥ 0.5), combining fine-tuning with SAHI raised recall from **24% to 69%** (people: 7% → 51%, vehicles: 31% → 77%), at the cost of 7–9× slower inference and lower precision. The fine-tuned model is included in `model/best.pt` (full val set: mAP50 0.366, mAP50-95 0.210), so the notebook runs in a few minutes on Colab without retraining.

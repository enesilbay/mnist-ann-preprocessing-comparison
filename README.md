# MNIST Rakam Siniflandirma Projesi

Bu proje, MNIST el yazisi rakam veri seti uzerinde yapay sinir agi
(ANN) modelleri egitir ve farkli girdi temsillerinin model basarisina
etkisini karsilastirir.

Projede iki temel ozellik cikarma yaklasimi denenir:

- Normalize edilmis ham piksel degerleri
- OpenCV ile histogram esitleme, Gaussian blur ve Canny kenar tespiti

Amac, ayni ANN mimarisi kullanildiginda ham piksel verisi ile kenar
ozelliklerinin performans farkini gormektir.

## Veri Seti

MNIST, gri tonlamali el yazisi rakam goruntulerinden olusur:

- 60.000 egitim goruntusu
- 10.000 test goruntusu
- 10 sinif: 0-9 arasi rakamlar
- Goruntu boyutu: 28 x 28 piksel

## On Isleme

Projede iki ayri on isleme yontemi kullanilir.

### Ham Piksel Verisi

Her goruntu `28 x 28` boyutundan `784` ozellige donusturulur ve piksel
degerleri `0-1` araligina normalize edilir.

### Kenar Ozellikleri

Her goruntu sirasiyla su islemlerden gecer:

1. Histogram esitleme
2. Gaussian blur
3. Canny kenar tespiti
4. Flattening ve normalizasyon

## Model Mimarisi

Iki deneyde de ayni ANN mimarisi kullanilir:

```text
Dense(256, relu)
Dropout(0.3)
Dense(128, relu)
Dropout(0.2)
Dense(64, relu)
Dense(10, softmax)
```

Model ayarlari:

- Optimizer: Adam
- Loss: sparse categorical crossentropy
- Metrik: accuracy
- Callback: validation loss uzerinden EarlyStopping

## Degerlendirme

Kod calistiginda su ciktilar uretilir:

- Egitim ve validation metrikleri
- Test loss
- Test accuracy
- Classification report
- Confusion matrix

Egitilen modeller `models/` klasorune kaydedilir.

## Son 3 Egitim Karsilastirmasi

Asagidaki tablo, projede son denenen uc egitim sonucunu karsilastirir.

| Deney | Validation Accuracy | Test Loss | Test Accuracy | Not |
| --- | ---: | ---: | ---: | --- |
| Guclu ANN + Edge Features | 0.9571 | 0.1678 | 0.9521 | Validation set ve EarlyStopping eklendikten sonraki ilk guclu ANN denemesi |
| Raw Pixels ANN | 0.9781 | 0.0686 | 0.9790 | Ham piksel verisiyle en basarili sonuc |
| Edge Features ANN | 0.9545 | 0.1636 | 0.9522 | OpenCV/Canny tabanli son deney |

Bu sonuclara gore ham piksel verisi, bu ANN mimarisinde kenar tabanli
OpenCV on islemeden daha basarili olmustur. Canny kenar tespiti rakamin
seklini yakalasa da bazi piksel yogunlugu bilgilerini kaybettigi icin
ANN modeli ham piksel verisinden daha fazla faydalanmistir.

## Calistirma

Sanal ortam olusturup bagimliliklari kurmak icin:

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

Projeyi calistirmak icin:

```powershell
python ann.py
```

Sanal ortami aktive etmeden calistirmak icin:

```powershell
.\venv\Scripts\python.exe ann.py
```

## Cikti Dosyalari

Egitimden sonra asagidaki model dosyalari olusur:

```text
models/mnist_ann_raw_pixels.keras
models/mnist_ann_edge_features.keras
```

## Notlar

MNIST veri setinde CNN modelleri genellikle daha yuksek basari verir.
Bu proje ise ANN modelleri ve farkli on isleme yontemlerinin
karsilastirilmasina odaklanir.

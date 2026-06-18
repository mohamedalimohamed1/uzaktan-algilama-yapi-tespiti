# Uzaktan Algılama ile Yapı Tespiti

## Genel Bakış

Bu projede, çok bantlı uydu görüntülerinden elde edilen görüntü parçaları kullanılarak yapı ve inşaat alanlarının tespit edilmesi amaçlanmıştır. Görüntüler 256×256 piksel boyutlarında parçalara ayrılmış, her parça için maske verileri hazırlanmış ve segmentasyon modeli ile yapı bölgelerinin tahmini gerçekleştirilmiştir.

Çalışma; maske üretimi ve kontrolü, veri ön işleme, model eğitimi, eğitim çıktılarının incelenmesi ve dashboard üzerinden görselleştirme adımlarından oluşur. Proje, uzaktan algılama verilerinde yapılaşma alanlarını piksel düzeyinde belirlemeye odaklanan uçtan uca bir teknik iş akışı sunar.

## Projenin Amacı

Projenin temel amacı, farklı yıllara ait uydu görüntülerinden yapılaşma alanlarını ayırabilen bir segmentasyon süreci oluşturmaktır. Bu kapsamda görüntü bantları işlenmiş, yapı/inşaat alanlarını temsil eden maskeler üretilmiş, parça tabanlı bir veri seti hazırlanmış ve model çıktıları dashboard ile görsel olarak incelenebilir hale getirilmiştir.

Bu yaklaşım, özellikle zaman içinde yapılaşma yoğunluğunun değişimini izlemek ve uzaktan algılama verilerinden anlamlı mekansal çıkarımlar üretmek için kullanılabilecek bir temel sunar.

## Veri Seti

Veri seti, Kocaeli bölgesine ait 2015, 2020 ve 2025 yıllarından elde edilen Sentinel-2 görüntüleri üzerinden hazırlanmıştır. Ön işleme adımında her görüntü 256×256 piksel parçalara ayrılmış, boş veya düşük bilgi içeren parçalar azaltılarak daha dengeli bir çalışma seti oluşturulmuştur.

Yerel çalışma çıktılarında doğrulanan görüntü parçası sayıları aşağıdaki gibidir:

| Yıl | Kaynak | Görüntü Parçası Sayısı | Parça Boyutu |
| --- | --- | ---: | --- |
| 2015 | Sentinel-2 | 1149 | 256×256 |
| 2020 | Sentinel-2 | 1154 | 256×256 |
| 2025 | Sentinel-2 | 1179 | 256×256 |
| Toplam | - | 3482 | 256×256 |

Her görüntü parçası için karşılık gelen maske dosyası da üretilmiştir. Çalışma klasöründe toplam 3482 görüntü ve 3482 maske parçası bulunmaktadır.

Veri bölünümü yerel çıktılarda şu şekildedir:

| Bölüm | Görüntü | Maske | Yaklaşık Oran | Açıklama |
| --- | ---: | ---: | ---: | --- |
| Eğitim | 2772 | 2772 | %80 | Modelin öğrenme süreci için kullanıldı |
| Doğrulama | 357 | 357 | %10 | Eğitim sırasında model performansını izlemek için kullanıldı |
| Test | 353 | 353 | %10 | Eğitimden bağımsız inceleme ve dashboard örnekleri için ayrıldı |

## Veri Hazırlama Süreci

Veri hazırlama akışı `src/01_preprocessing.py` dosyasında tanımlanmıştır. Bu betik, Sentinel-2 bantlarını okuyarak ortak çözünürlüğe getirir ve yapı alanlarını ayırmaya yardımcı olan indeks tabanlı maske üretimi uygular.

Kullanılan başlıca bant ve indeks yaklaşımı:

- Kırmızı, yeşil, mavi, NIR ve SWIR bantlarının okunması
- 20 m çözünürlüklü SWIR bandının referans görüntü boyutuna yeniden örneklenmesi
- Değerlerin 0-1 aralığına normalize edilmesi
- NDVI ile bitki alanlarının elenmesi
- NDWI ile su alanlarının elenmesi
- NDBI ve BSI ile yapı/toprak ayrımının desteklenmesi
- Çok karanlık alanların maskeden çıkarılması
- Görüntülerin 256×256 piksel parçalara ayrılması
- Az bilgi taşıyan boş parçaların azaltılması
- Parçaların eğitim, doğrulama ve test klasörlerine dağıtılması

Maske kontrol süreci `src/00_maske_test.py` ile desteklenir. Bu adım, görüntü-maske uyumunu ve üretilen maskelerin görsel tutarlılığını incelemek için kullanılır.

## Model Eğitimi

Model eğitimi için ana betik `src/02_train.py` dosyasıdır. Bu dosyada PyTorch ile tanımlanmış `SimpleUNet` adlı U-Net tabanlı bir segmentasyon mimarisi bulunur.

Kodda görülen eğitim ayarları:

| Ayar | Değer |
| --- | --- |
| Model | SimpleUNet |
| Mimari | Encoder-decoder yapılı U-Net tabanlı segmentasyon modeli |
| Giriş | Çok bantlı görüntü parçası |
| Çıkış | Tek kanallı ikili yapı maskesi |
| Kayıp fonksiyonu | `BCEWithLogitsLoss` |
| Optimizasyon | Adam |
| Öğrenme oranı | 0.001 |
| Epoch | 5 |
| Batch size | 8 |
| Eğitim cihazı | CUDA varsa GPU, yoksa CPU |

Model mimarisi encoder, bottleneck ve decoder bloklarından oluşur. Decoder tarafında skip connection kullanılarak encoder katmanlarındaki uzamsal bilgiler yeniden değerlendirilir. Çıkış katmanı tek kanallı maske tahmini üretir.

Yerel çalışma klasöründe ayrıca dashboard tarafından kullanılan Keras biçimli eğitilmiş model dosyaları da bulunmaktadır:

| Dosya | Boyut | Açıklama |
| --- | ---: | --- |
| `model_output/models/insaat_tespit_modeli_best.h5` | 90 MB | Dashboard tarafından yüklenen en iyi model çıktısı |
| `model_output/models/insaat_tespit_modeli_final.h5` | 90 MB | Final model çıktısı |

## Model Sonuçları

`model_output/logs/training_log.csv` dosyasında eğitim sürecine ait metrikler bulunmaktadır. Son kayıtta görülen değerler aşağıdaki gibidir:

| Epoch | Eğitim Accuracy | Doğrulama Accuracy | Eğitim IoU | Doğrulama IoU | Eğitim Loss | Doğrulama Loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0.9807 | 0.9818 | 0.3955 | 0.3362 | 0.0448 | 0.0416 |

Bu değerler eğitim log dosyasından alınmıştır. Farklı deneyler veya model sürümleri için metrikler ayrıca doğrulanmalı ve aynı veri bölünümü üzerinde karşılaştırılmalıdır.

## Dashboard ve Görselleştirme

`src/03_dashboard.py`, model çıktılarının görsel olarak incelenmesi için Dash tabanlı bir arayüz sağlar. Dashboard, test veri setinden örnek görüntüler seçerek geçmiş yıl görüntüsü, güncel görüntü ve model tarafından üretilen yapı maskesini birlikte gösterir.

Dashboard bileşenleri şunları kapsar:

- Test klasöründen rastgele örnek seçimi
- 2025 görüntüsü için yapı maskesi tahmini
- 2015 görüntüsüyle karşılaştırmalı görünüm
- Tahmin maskesinin kırmızı bindirme olarak gösterilmesi
- Yapı yoğunluğu oranının hesaplanması
- Eğitim ve doğrulama loss grafiklerinin gösterilmesi
- IoU skorlarının epoch bazında görselleştirilmesi

Bu arayüz, model davranışını hem metrikler hem de görsel örnekler üzerinden incelemek için hazırlanmıştır.

## Kullanılan Teknolojiler

| Alan | Teknolojiler |
| --- | --- |
| Programlama dili | Python |
| Görüntü okuma ve işleme | rasterio, Pillow |
| Sayısal işlem | NumPy, pandas |
| Model geliştirme | PyTorch, TensorFlow/Keras, scikit-learn |
| Görselleştirme | matplotlib, Dash, Plotly, Dash Bootstrap Components |
| Veri formatları | `.npy`, `.h5`, `.csv`, `.png` |

## Proje Yapısı

```text
uzaktanAlgilama_projesi/
├── src/
│   ├── 00_maske_test.py        # Görüntü-maske kontrol adımı
│   ├── 01_preprocessing.py     # Veri hazırlama ve parçalama işlemleri
│   ├── 02_train.py             # Model eğitimi
│   └── 03_dashboard.py         # Sonuçların görselleştirilmesi
├── output/                     # Üretilen veri parçaları ve görseller
├── model_output/               # Eğitilen model dosyaları ve loglar
└── Rapor/                      # Proje raporu
```

## Kurulum

Python sanal ortamı oluşturup bağımlılıkları yüklemek için:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Projede kullanılan bazı kütüphaneler büyük ML ve görüntü işleme bağımlılıkları içerir. Kurulumdan önce Python sürümünün ve donanım ortamının bu paketlerle uyumlu olduğundan emin olunmalıdır.

## Kullanım

Betikler aşağıdaki sırayla kullanılabilir. Çalıştırmadan önce gerekli uydu görüntüsü yollarının ve yerel veri klasörlerinin doğru hazırlandığından emin olunmalıdır.

```bash
python src/00_maske_test.py
python src/01_preprocessing.py
python src/02_train.py
python src/03_dashboard.py
```

Betik açıklamaları:

- `00_maske_test.py`: Bantlar ve maskeler üzerinde ilk kontrol/görsel inceleme adımı
- `01_preprocessing.py`: Sentinel-2 bantlarından maske ve veri parçası üretimi
- `02_train.py`: U-Net tabanlı segmentasyon modelinin eğitimi
- `03_dashboard.py`: Model çıktılarının ve eğitim loglarının dashboard üzerinden incelenmesi

## Büyük Dosya ve Çıktı Yönetimi

Bu projede üretilen `.npy` veri parçaları ve `.h5` model dosyaları yüksek boyutlu çalışma çıktılarıdır. Bu nedenle kaynak kod deposu hafif tutulmuş, büyük veri/model çıktıları proje çalışma ortamında ayrı şekilde saklanacak biçimde düzenlenmiştir.

Yerel çalışma klasöründe doğrulanan çıktı hacmi:

| Çıktı Türü | Adet | Yaklaşık Boyut |
| --- | ---: | ---: |
| `.npy` veri parçaları | 6964 | 4.57 GB |
| `.h5` model dosyaları | 2 | 180 MB |
| Eğitim log dosyası | 1 | küçük boyutlu |

Bu dosyaların paylaşılması gerekiyorsa, dosya boyutu, lisans durumu ve içerik uygunluğu ayrıca değerlendirilmelidir.

## Sınırlılıklar

- Veri seti, seçilen yıllar ve bölge ile sınırlıdır.
- Üretilen maskeler indeks tabanlı ön işleme kurallarına bağlıdır; hatalı eşikler model performansını etkileyebilir.
- Büyük veri ve model çıktıları kaynak kod deposundan ayrı tutulur.
- Dashboard örnekleri test klasöründeki mevcut parçalara bağlıdır.
- Log dosyasındaki metrikler mevcut eğitim çıktısını yansıtır; farklı eğitim koşullarında sonuçlar değişebilir.
- Bu çalışma üretim ortamı dağıtımı veya gerçek zamanlı servis mimarisi iddiası taşımaz.

## Gelecek Geliştirmeler

- Daha geniş coğrafi alanlar ve farklı yıllar ile veri setini büyütmek
- Maske üretim kurallarını elle doğrulanmış referans verilerle karşılaştırmak
- Eğitim parametrelerini yapılandırma dosyası üzerinden yönetmek
- Model değerlendirmesine Dice, F1, precision ve recall metriklerini eklemek
- Dashboard üzerinde kullanıcı kontrollü örnek seçimi sağlamak
- Küçük ve paylaşılabilir bir demo veri seti hazırlamak


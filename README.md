# Araç Plaka Ön İşleme

Dijital Görüntü Çözümleme dersi için hazırlanmış bir ön işleme boru hattıdır. Sentetik araç ön görünümünden plaka bölgesi ayrılır; renk dönüşümü, gürültü temizleme, eşikleme, morfoloji ve kenar bulma adımlarıyla karakterler okunabilir hâle getirilir.

Kaynak görüntü `images/arac_plaka.jpg` dosyasıdır. Plaka metni `34 ABC 123` olarak üretilmiştir.

## Teknolojiler

- Python 3.13
- OpenCV
- NumPy
- Matplotlib
- Jupyter

## Klasör yapısı

```text
.
├── images/
│   └── arac_plaka.jpg
├── outputs/
│   ├── 01_temel_donusumler.png
│   ├── 02_filtre_ve_kenar.png
│   └── 03_morfoloji_ve_ozet.png
├── 01_temel_donusumler.ipynb
├── 02_filtre_ve_kenar.ipynb
├── 03_morfoloji_ve_ozet.ipynb
├── requirements.txt
└── README.md
```

## Aşamalar

### 1. Temel dönüşümler

`01_temel_donusumler.ipynb` görüntüyü okur, BGR sırasını RGB'ye çevirir ve matris boyutu, kanal sayısı ile piksel tipini yazdırır. Gri tonlama ve HSV dönüşümünden sonra NumPy dilimleme ile yatay ters çevirme, OpenCV ile dikey ters çevirme ve 90° döndürme uygulanır. Plaka, `rgb[436:550, 258:702]` dilimiyle kırpılır.

### 2. Filtre ve kenar

`02_filtre_ve_kenar.ipynb` aynı plakayı `(400, 100)` boyutuna getirip gri tona çevirir. Tuz-biber gürültüsü eklenir; Gaussian bulanıklaştırma lekeleri bırakırken median filtre uç pikselleri temizler. Histogram eşitleme, Otsu eşikleme ve Canny kenar bulma ile karakter sınırları çıkarılır.

### 3. Morfoloji ve özet

`03_morfoloji_ve_ozet.ipynb` median filtre ve ters Otsu eşikleme ile siyah zemin üzerinde beyaz karakter üretir. `3×3` yapısal elemanla erozyon ince artıkları siler, genişletme kopuk çizgileri birleştirir. Son figür, hattın altı durağını yan yana toplar: orijinal araç, plaka bölgesi, median filtre, Otsu, morfolojik genişletme ve Canny kenar.

## Kurulum ve çalıştırma

```bash
pip install -r requirements.txt
python -m notebook
```

Notebook'lar yukarıdaki sırayla açılır. Her biri `images/arac_plaka.jpg` dosyasını okur ve karşılaştırma figürünü `outputs/` klasörüne kaydeder.

## Karşılaştırma grafikleri

![Temel Dönüşümler](outputs/01_temel_donusumler.png)

![Filtre ve Kenar](outputs/02_filtre_ve_kenar.png)

![Morfoloji ve Özet](outputs/03_morfoloji_ve_ozet.png)

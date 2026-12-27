# Araç Plaka Ön İşleme

Dijital Görüntü Çözümleme dersi için araç görüntüsünden plaka bölgesini ayıran ve karakterleri öne çıkaran bir ön işleme akışıdır. Görüntü `images/araba.jpg` dosyasından okunur. Bu dosya yoksa `images/` klasöründeki ilk `.jpg`, `.jpeg` veya `.png` kullanılır.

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
│   ├── plaka_roi.png
│   ├── plaka_temiz.png
│   └── plaka_final.png
├── 01_temel_donusumler.ipynb
├── 02_filtre_ve_kenar.ipynb
├── 03_morfoloji_ve_ozet.ipynb
├── requirements.txt
└── README.md
```

## Aşamalar

### 1. Temel dönüşümler ve plaka bulma

`01_temel_donusumler.ipynb` araç görüntüsünü okur. BGR görüntü RGB, gri ve HSV uzaylarına çevrilir ve yan yana gösterilir. Plaka, bilateral filtre, Canny kenarları, konturlar ve dört köşeli dikdörtgen yaklaşımıyla aranır. En-boy oranı 3.0 ile 6.0 arasında olan aday seçilir ve yeşil dikdörtgenle işaretlenir. Kırpılan plaka `outputs/plaka_roi.png` dosyasına yazılır. Kontur bulunamazsa orta-alt bölge yedek ROI olarak kırpılır.

### 2. Filtre ve kenar

`02_filtre_ve_kenar.ipynb` kırpılmış plakayı okur. Tuz-biber gürültüsü eklenir; Gaussian ve median filtre sonuçları karşılaştırılır. Median çıktısına Otsu eşikleme ve Canny kenar tespiti uygulanır. İkili plaka `outputs/plaka_temiz.png` olarak kaydedilir.

### 3. Morfoloji ve özet

`03_morfoloji_ve_ozet.ipynb` ikili plakayı okur. Erozyon kenar parazitlerini siler, genişletme harf hatlarını onarır. Sonuç `outputs/plaka_final.png` dosyasına yazılır. Ham plaka, eşiklenmiş plaka ve final plaka aynı figürde gösterilir.

## Kurulum ve çalıştırma

```bash
pip install -r requirements.txt
python -m notebook
```

Notebook'lar sırayla çalıştırılır: önce plaka kırpılır, sonra filtre uygulanır, en son morfoloji yapılır.

## Sonuçlar

![Plaka ROI](outputs/plaka_roi.png)

![Temiz plaka](outputs/plaka_temiz.png)

![Final plaka](outputs/plaka_final.png)

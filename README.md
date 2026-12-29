# Araç Plaka Tespiti, Ön İşleme ve Karakter Segmentasyonu

Bu proje, harici yapay zekâ veya OCR kütüphanesi kullanmadan araç fotoğraflarındaki plakayı tespit eder, ön işler ve karakterleri ayırır. Tüm görüntü işleme adımları OpenCV ve NumPy ile yapılır. Streamlit arayüzü sonucu tarayıcıda gösterir.

## Proje yapısı

```text
.
├── 01_temel_donusumler.ipynb
├── 02_filtre_ve_kenar.ipynb
├── 03_morfoloji_ve_ozet.ipynb
├── app.py
├── images/
├── outputs/
├── requirements.txt
└── README.md
```

- `01_temel_donusumler.ipynb`: temel dönüşümler ve plaka bölgesinin ayrılması
- `02_filtre_ve_kenar.ipynb`: filtreleme, eşikleme ve kenar işlemleri
- `03_morfoloji_ve_ozet.ipynb`: morfolojik temizlik ve sonuç özeti
- `app.py`: plaka tespiti, ön işleme ve karakter segmentasyonu için Streamlit uygulaması

## Kurulum

```bash
pip install -r requirements.txt
```

## Çalıştırma

```bash
streamlit run app.py
```

Uygulama varsayılan olarak `images/araba.jpeg` görüntüsünü açar. Sol menüden başka bir araç fotoğrafı yüklenebilir.

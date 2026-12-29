import cv2
import numpy as np
import streamlit as st

st.set_page_config(page_title="Araç Plaka Ön İşleme ve Karakter Segmentasyonu", layout="wide")
st.title("Araç Plaka Ön İşleme ve Karakter Segmentasyonu")
yuklenen = st.sidebar.file_uploader("Araç görüntüsü", type=["jpg", "jpeg", "png"])
median_boyut = st.sidebar.selectbox("Median filtre kernel boyutu", [3, 5])
morf_boyut = st.sidebar.selectbox("Morfoloji kernel boyutu", [3, 5])


def goruntu_oku(yuklenen):
    if yuklenen is None:
        return cv2.imread("images/araba.jpeg")
    return cv2.imdecode(np.frombuffer(yuklenen.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)


def kose_sirala(pts):
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    toplam = pts.sum(axis=1)
    fark = np.diff(pts, axis=1).ravel()
    return np.array([
        pts[np.argmin(toplam)],
        pts[np.argmin(fark)],
        pts[np.argmax(toplam)],
        pts[np.argmax(fark)],
    ], dtype=np.float32)


def rect_olcu(rect):
    pts = kose_sirala(cv2.boxPoints(rect))
    gen = 0.5 * (np.linalg.norm(pts[1] - pts[0]) + np.linalg.norm(pts[2] - pts[3]))
    yuk = 0.5 * (np.linalg.norm(pts[3] - pts[0]) + np.linalg.norm(pts[2] - pts[1]))
    if gen < yuk:
        gen, yuk = yuk, gen
        pts = np.array([pts[3], pts[0], pts[1], pts[2]], dtype=np.float32)
    return float(gen), float(yuk), pts


def maske_ici(img, pts):
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(pts).astype(np.int32), 255)
    return mask


def gecis_sayisi(gri, pts):
    sol = 0.5 * (pts[0] + pts[3])
    sag = 0.5 * (pts[1] + pts[2])
    n = max(int(np.linalg.norm(sag - sol)), 8)
    xs = np.clip(np.round(np.linspace(sol[0], sag[0], n)).astype(int), 0, gri.shape[1] - 1)
    ys = np.clip(np.round(np.linspace(sol[1], sag[1], n)).astype(int), 0, gri.shape[0] - 1)
    satir = gri[ys, xs].astype(np.float32)
    bulanik = cv2.GaussianBlur(satir.reshape(1, -1), (5, 1), 0).ravel()
    ikili = bulanik >= float(np.median(bulanik))
    return int(np.count_nonzero(ikili[1:] != ikili[:-1]))


def mavi_oran(hsv, pts):
    sag_ust = pts[0] + 0.18 * (pts[1] - pts[0])
    sag_alt = pts[3] + 0.18 * (pts[2] - pts[3])
    bolge = np.array([pts[0], sag_ust, sag_alt, pts[3]], dtype=np.float32)
    mask = maske_ici(hsv, bolge)
    if int(mask.sum()) == 0:
        return 0.0
    mavi = cv2.inRange(hsv, (95, 70, 50), (135, 255, 255))
    return float(cv2.mean(mavi, mask=mask)[0]) / 255.0


def kutu_uygun(w, h):
    return h > 0 and 55 <= w <= 500 and 2.1 <= (w / float(h)) <= 6.2


def aday_ekle(adaylar, kontur):
    if kontur is None or len(kontur) < 4:
        return
    x, y, w, h = cv2.boundingRect(kontur)
    gen, yuk, pts = rect_olcu(cv2.minAreaRect(kontur))
    if kutu_uygun(w, h) or (yuk > 1 and 55 <= gen <= 500 and 2.1 <= gen / yuk <= 6.2):
        adaylar.append(pts)


def konturlari_ekle(adaylar, ikili, dort_kose=False):
    konturlar, _ = cv2.findContours(ikili, cv2.RETR_TREE if dort_kose else cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for kontur in konturlar:
        if dort_kose:
            yaklasik = cv2.approxPolyDP(kontur, 0.02 * cv2.arcLength(kontur, True), True)
            if len(yaklasik) == 4:
                aday_ekle(adaylar, yaklasik)
        else:
            aday_ekle(adaylar, kontur)


def adaylari_uret(kucuk):
    gri = cv2.cvtColor(kucuk, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(kucuk, cv2.COLOR_BGR2HSV)
    adaylar = []
    blackhat = cv2.morphologyEx(gri, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 7)))
    sobel = np.absolute(cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=3))
    sobel = cv2.normalize(sobel, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, esik = cv2.threshold(sobel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kapali = cv2.morphologyEx(esik, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (23, 5)))
    acik = cv2.morphologyEx(kapali, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3)))
    konturlari_ekle(adaylar, kapali)
    konturlari_ekle(adaylar, acik)
    kenar = cv2.Canny(cv2.bilateralFilter(gri, 11, 17, 17), 30, 120)
    kenar = cv2.dilate(kenar, np.ones((3, 3), np.uint8), iterations=1)
    konturlari_ekle(adaylar, kenar, dort_kose=True)
    beyaz = cv2.inRange(hsv, (0, 0, 135), (180, 74, 255))
    beyaz = cv2.morphologyEx(beyaz, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (21, 7)))
    konturlari_ekle(adaylar, beyaz)
    return adaylar, gri, hsv


def en_uzun_kosu(oran, esik):
    en_iyi = (0, 0, -1)
    bas = None
    degerler = list(oran >= esik) + [False]
    for i, iyi in enumerate(degerler):
        if iyi and bas is None:
            bas = i
        if (not iyi) and bas is not None:
            if i - bas > en_iyi[0]:
                en_iyi = (i - bas, bas, i - 1)
            bas = None
    return en_iyi[1], en_iyi[2]


def parlak_sikistir(hsv, pts):
    gen, yuk, pts = rect_olcu(cv2.minAreaRect(pts))
    hedef_w = max(int(round(gen)), 20)
    hedef_h = max(int(round(yuk)), 8)
    hedef = np.array([[0, 0], [hedef_w - 1, 0], [hedef_w - 1, hedef_h - 1], [0, hedef_h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts.astype(np.float32), hedef)
    yama = cv2.warpPerspective(hsv[:, :, 2], M, (hedef_w, hedef_h))
    satir = (yama >= 115).mean(axis=1)
    y1, y2 = en_uzun_kosu(satir, 0.28)
    if y2 - y1 < 4 or (y2 - y1) < 0.40 * hedef_h:
        return pts
    pay = max(1, int(round(0.08 * hedef_h)))
    y1 = max(0, y1 - pay)
    y2 = min(hedef_h - 1, y2 + pay)
    koseler = np.array([[0, y1], [hedef_w - 1, y1], [hedef_w - 1, y2], [0, y2]], dtype=np.float32)
    inv = cv2.getPerspectiveTransform(hedef, pts.astype(np.float32))
    geri = cv2.perspectiveTransform(koseler.reshape(1, 4, 2), inv).reshape(4, 2)
    return kose_sirala(geri)


def plaka_bul(bgr):
    yukseklik, genislik = bgr.shape[:2]
    olcek = 900.0 / genislik
    kucuk = cv2.resize(bgr, (900, int(round(yukseklik * olcek))), interpolation=cv2.INTER_AREA)
    adaylar, gri, hsv = adaylari_uret(kucuk)
    en_iyi = None
    vkanal = hsv[:, :, 2]
    for pts in adaylar:
        pts = parlak_sikistir(hsv, pts)
        gen, yuk, pts = rect_olcu(cv2.minAreaRect(pts))
        x, y, w, h = cv2.boundingRect(np.round(pts).astype(np.int32))
        if not (kutu_uygun(w, h) or kutu_uygun(gen, yuk)):
            continue
        mask = maske_ici(vkanal, pts)
        if int(mask.sum()) == 0:
            continue
        degerler = vkanal[mask > 0]
        ortalama = float(degerler.mean())
        ortanca = float(np.median(degerler))
        if ortalama < 115 and ortanca < 115:
            continue
        gecis = gecis_sayisi(gri, pts)
        if gecis < 10:
            continue
        mavi = mavi_oran(hsv, pts)
        skor = float(gecis) * max(ortalama, ortanca)
        if mavi >= 0.12:
            skor *= 2.0
        if en_iyi is None or skor > en_iyi[0]:
            en_iyi = (skor, pts)
    if en_iyi is None:
        return None
    pts = sola_mavi_ekle(hsv, en_iyi[1])
    return deskew_kirp(bgr, pts, olcek)


def sola_mavi_ekle(hsv, pts):
    gen, yuk, pts = rect_olcu(cv2.minAreaRect(pts))
    sol_orta = 0.5 * (pts[0] + pts[3])
    yon = pts[0] - pts[1]
    norm = np.linalg.norm(yon)
    if norm < 1:
        return pts
    yon = yon / norm
    ornek = []
    for t in np.linspace(0.02, 0.16, 8):
        p = sol_orta + yon * (gen * t)
        x, y = int(round(p[0])), int(round(p[1]))
        if 0 <= x < hsv.shape[1] and 0 <= y < hsv.shape[0]:
            ornek.append(hsv[y, x])
    if not ornek:
        return pts
    ornek = np.array(ornek)
    mavi = ((ornek[:, 0] >= 95) & (ornek[:, 0] <= 135) & (ornek[:, 1] >= 70) & (ornek[:, 2] >= 50)).mean()
    if mavi < 0.25:
        return pts
    kay = gen * 0.12
    pts = pts.copy()
    pts[0] = pts[0] + yon * kay
    pts[3] = pts[3] + yon * kay
    return pts


def deskew_kirp(bgr, pts, olcek):
    pts = pts / olcek
    merkez = pts.mean(axis=0)
    pts = merkez + (pts - merkez) * 1.02
    gen = 0.5 * (np.linalg.norm(pts[1] - pts[0]) + np.linalg.norm(pts[2] - pts[3]))
    yuk = 0.5 * (np.linalg.norm(pts[3] - pts[0]) + np.linalg.norm(pts[2] - pts[1]))
    hedef_w = max(int(round(gen)), 40)
    hedef_h = max(int(round(yuk)), 12)
    hedef = np.array([[0, 0], [hedef_w - 1, 0], [hedef_w - 1, hedef_h - 1], [0, hedef_h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts.astype(np.float32), hedef)
    roi = cv2.warpPerspective(bgr, M, (hedef_w, hedef_h), flags=cv2.INTER_CUBIC)
    return roi, np.round(pts).astype(np.int32)


def isle(roi, median_boyut, morf_boyut):
    plaka = cv2.resize(roi, (420, 95), interpolation=cv2.INTER_AREA)
    gri = cv2.cvtColor(plaka, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gri)
    median = cv2.medianBlur(clahe, median_boyut)
    otsu, ikili = cv2.threshold(median, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cekirdek = cv2.getStructuringElement(cv2.MORPH_RECT, (morf_boyut, morf_boyut))
    temiz = cv2.morphologyEx(ikili, cv2.MORPH_OPEN, cekirdek)
    temiz = cv2.morphologyEx(temiz, cv2.MORPH_CLOSE, cekirdek)
    return plaka, clahe, median, otsu, temiz


def karakterleri_bul(ikili, plaka):
    temiz = ikili.copy()
    temiz[:2, :] = 0
    temiz[-2:, :] = 0
    temiz[:, :2] = 0
    temiz[:, -2:] = 0
    hsv = cv2.cvtColor(plaka, cv2.COLOR_BGR2HSV)
    mavi = cv2.inRange(hsv, (95, 70, 50), (135, 255, 255))
    mavi = cv2.dilate(mavi, np.ones((3, 3), np.uint8), iterations=1)
    temiz[mavi > 0] = 0
    konturlar, _ = cv2.findContours(temiz, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    yukseklik = ikili.shape[0]
    kutular = []
    for kontur in konturlar:
        x, y, w, h = cv2.boundingRect(kontur)
        merkez_y = y + h / 2.0
        oran = w / float(h) if h else 0.0
        if yukseklik * 0.25 <= merkez_y <= yukseklik * 0.75 and yukseklik * 0.38 <= h <= yukseklik * 0.86 and 0.15 <= oran <= 1.05:
            kutular.append((x, y, w, h))
    return sorted(kutular)


def psnr(a, b):
    fark = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 99.0 if fark == 0 else float(10.0 * np.log10((255.0 ** 2) / fark))


bgr = goruntu_oku(yuklenen)
sonuc = None if bgr is None else plaka_bul(bgr)
if sonuc is None:
    st.error("Plaka Tespit Edilemedi")
    st.stop()

roi, kutu = sonuc
plaka, clahe, median, otsu, temiz = isle(roi, median_boyut, morf_boyut)
kutular = karakterleri_bul(temiz, plaka)
isaretli = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
cv2.polylines(isaretli, [kutu], True, (0, 255, 0), max(3, bgr.shape[1] // 400))
roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
segment = cv2.cvtColor(plaka, cv2.COLOR_BGR2RGB)
for x, y, w, h in kutular:
    cv2.rectangle(segment, (x, y), (x + w, y + h), (0, 255, 0), 2)

st.success(f"Plaka Tespit Edildi — {len(kutular)} Karakter Segmenti Ayıklandı")
s1, s2, s3, s4 = st.columns(4)
s1.image(isaretli, caption="Araç Üzerinde Plaka Tespiti", use_container_width=True)
s2.image(roi_rgb, caption="Kesilen Plaka (ROI)", use_container_width=True)
s3.image(temiz, caption="Median + Otsu + Morfoloji İkili Plaka", use_container_width=True)
s4.image(segment, caption="Karakter Segmentasyonu", use_container_width=True)
m1, m2, m3 = st.columns(3)
m1.metric("Otsu Eşik Değeri", f"{otsu:.1f}")
m2.metric("Plaka Boyutu (px)", f"{roi.shape[1]} x {roi.shape[0]}")
m3.metric("Gürültü Temizleme PSNR", f"{psnr(clahe, median):.2f} dB")

import os
import numpy as np
import rasterio
import cv2
import matplotlib.pyplot as plt

# --- AYARLAR ---
# Burayı kendi 2025 veri klasörünle güncelle
BASE_PATH = "../uydu_goruntuleri/2015_data" 

# --- HASSASİYET AYARLARI (Burayı değiştireceğiz) ---
NDVI_THRESH = 0.25  # Bitki Eşiği (Altındaysa bitki değildir)
NDWI_THRESH = 0.0   # Su Eşiği (Altındaysa su değildir)
BSI_THRESH  = 0.05  # KRİTİK AYAR: Toprak Eşiği. 
                    # Bu değeri artırırsan (örn: 0.1), daha az toprağı eler.
                    # Bu değeri düşürürsen (örn: 0.0 veya -0.1), daha çok toprağı eler (Dağlar yok olur).

def find_band(base, suffix):
    for root, _, files in os.walk(base):
        for f in files:
            if f.lower().endswith(suffix.lower()): return os.path.join(root, f)
    return None

def create_advanced_mask(red, green, blue, nir, swir):
    np.seterr(divide='ignore', invalid='ignore')
    
    # --- 1. İNDEKSLERİN HESAPLANMASI ---
    
    # NDVI (Bitki)
    ndvi = (nir - red) / (nir + red + 1e-7)
    
    # NDWI (Su)
    ndwi = (green - nir) / (green + nir + 1e-7)
    
    # NDBI (Yapılaşma - Toprakla karışır)
    ndbi = (swir - nir) / (swir + nir + 1e-7)
    
    # BSI (Bare Soil Index - Çıplak Toprak İndeksi)
    # Formül: ((SWIR + Red) - (NIR + Blue)) / ((SWIR + Red) + (NIR + Blue))
    bsi = ((swir + red) - (nir + blue)) / ((swir + red) + (nir + blue) + 1e-7)
    
    # Parlaklık
    brightness = (red + green + blue) / 3.0
    
    # --- 2. MASKELEME MANTIĞI (ELEME YÖNTEMİ) ---
    
    # Adım 1: Her yeri "Bina Adayı" (1) yap
    mask = np.ones_like(red, dtype='uint8')
    
    # Adım 2: SU ise SİL (0 yap)
    mask[ndwi > NDWI_THRESH] = 0
    
    # Adım 3: BİTKİ ise SİL (0 yap)
    mask[ndvi > NDVI_THRESH] = 0
    
    # Adım 4: TOPRAK ise SİL (0 yap) - DAĞLARI BURADA SİLİYORUZ
    # BSI değeri yüksekse orası kesin topraktır.
    mask[bsi > BSI_THRESH] = 0 
    
    # Adım 5: Çok karanlıksa (Gölge/Derin Su) SİL
    mask[brightness < 0.04] = 0
    
    # Adım 6: Yapılaşma İndeksi (NDBI) çok düşükse (destekleyici kontrol) SİL
    mask[ndbi < -0.15] = 0

    return mask, bsi # BSI haritasını da döndür ki görelim

# --- TEST ---
print("🔍 Kalibrasyon Testi Başlıyor...")

try:
    path_r = find_band(BASE_PATH, "_B04_10m.JP2")
    path_g = find_band(BASE_PATH, "_B03_10m.JP2")
    path_b = find_band(BASE_PATH, "_B02_10m.JP2")
    path_n = find_band(BASE_PATH, "_B08_10m.JP2")
    path_s = find_band(BASE_PATH, "_B11_20m.JP2")

    if not all([path_r, path_g, path_b, path_n, path_s]):
        print("Bantlar bulunamadı!")
        exit()

    with rasterio.open(path_r) as src: 
        R = src.read(1).astype('float32')
        shape = R.shape
    with rasterio.open(path_g) as src: G = cv2.resize(src.read(1).astype('float32'), (shape[1], shape[0]))
    with rasterio.open(path_b) as src: B = cv2.resize(src.read(1).astype('float32'), (shape[1], shape[0]))
    with rasterio.open(path_n) as src: N = cv2.resize(src.read(1).astype('float32'), (shape[1], shape[0]))
    with rasterio.open(path_s) as src: S = cv2.resize(src.read(1).astype('float32'), (shape[1], shape[0]))

    # Normalizasyon
    R, G, B, N, S = R/10000.0, G/10000.0, B/10000.0, N/10000.0, S/10000.0
    
    # Maske Üret
    print(f"BSI Eşiği: {BSI_THRESH} ile hesaplanıyor...")
    mask, bsi_map = create_advanced_mask(R, G, B, N, S)
    
    # --- GÖRSELLEŞTİRME ---
    plt.figure(figsize=(18, 6))
    
    # 1. RGB
    plt.subplot(1, 3, 1)
    plt.imshow(np.clip(np.dstack((R, G, B))*3.5, 0, 1))
    plt.title("Gerçek Görüntü (RGB)")
    plt.axis('off')

    # 2. BSI Haritası (Toprak Neresi?)
    plt.subplot(1, 3, 2)
    plt.imshow(bsi_map, cmap='jet') # Sıcak renkler toprak demektir
    plt.title("Toprak Haritası (Kırmızı = Kesin Toprak)")
    plt.colorbar()
    plt.axis('off')
    
    # 3. Sonuç Maske
    plt.subplot(1, 3, 3)
    plt.imshow(mask, cmap='gray')
    plt.title(f"SONUÇ MASKE (BSI Thresh: {BSI_THRESH})")
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

except Exception as e:
    print(f"Hata: {e}")
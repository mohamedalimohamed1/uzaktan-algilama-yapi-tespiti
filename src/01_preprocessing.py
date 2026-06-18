import os
import numpy as np
import rasterio
import cv2
import random
import shutil

# --- 1. AYARLAR ---
PATCH_SIZE = 256
TRAIN_RATIO = 0.80
VAL_RATIO   = 0.10
TEST_RATIO  = 0.10

# HASSASİYET AYARLARI (Testlerde bulduğumuz değerler)
# Bu ayarlar dağları toprak olarak işaretleyip eler.
BSI_THRESH  = 0.05  # Toprak Eşiği
NDVI_THRESH = 0.25  # Bitki Eşiği
NDWI_THRESH = 0.0   # Su Eşiği

# Klasör Yolları
BASE_DIRS = {
    "2015": "../uydu_goruntuleri/2015_data",
    "2020": "../uydu_goruntuleri/2020_data",
    "2025": "../uydu_goruntuleri/2025_data"
}

# Çıktı Yolu
OUTPUT_DIR = "../model_output/output/dataset_unet"

# --- 2. YARDIMCI FONKSİYONLAR ---
def find_band_path(root_dir, resolution, band_suffix):
    """Derin klasörlerde bant dosyasını arar."""
    for root, dirs, files in os.walk(root_dir):
        if resolution in root: 
            for file in files:
                if file.lower().endswith(band_suffix.lower()):
                    return os.path.join(root, file)
    return None

def read_and_resize(path, target_shape):
    """Görüntüyü okur ve referans boyuta (10m) getirir."""
    with rasterio.open(path) as src:
        data = src.read(1).astype('float32')
        # Boyut uyuşmazlığı varsa (SWIR genelde küçüktür) büyüt
        if data.shape != target_shape:
            data = cv2.resize(data, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_CUBIC)
        return data

def create_final_mask(red, green, blue, nir, swir):
    """
    DAĞLARI, SUYU VE ORMANI ELEYEN GELİŞMİŞ MASKE
    """
    np.seterr(divide='ignore', invalid='ignore')
    
    # --- İndeksler ---
    ndvi = (nir - red) / (nir + red + 1e-7)         # Bitki
    ndwi = (green - nir) / (green + nir + 1e-7)     # Su
    ndbi = (swir - nir) / (swir + nir + 1e-7)       # Yapılaşma
    
    # Bare Soil Index (Toprak) - Dağları elemek için kritik!
    bsi = ((swir + red) - (nir + blue)) / ((swir + red) + (nir + blue) + 1e-7)
    
    # Parlaklık (Su karanlıktır kontrolü için)
    brightness = (red + green + blue) / 3.0
    
    # --- Eleme Mantığı ---
    # Başlangıçta her yer "Bina Adayı" (1) olsun
    mask = np.ones_like(red, dtype='uint8')
    
    # 1. SUYU SİL
    mask[ndwi > NDWI_THRESH] = 0
    
    # 2. BİTKİYİ SİL
    mask[ndvi > NDVI_THRESH] = 0
    
    # 3. TOPRAĞI VE DAĞLARI SİL (Test ettiğimiz kritik ayar)
    mask[bsi > BSI_THRESH] = 0
    
    # 4. GÖLGE VE DERİN SULARI SİL (Çok karanlık yerler)
    mask[brightness < 0.04] = 0
    
    # 5. YAPILAŞMA SİNYALİ ÇOK ZAYIFSA SİL (Destekleyici)
    mask[ndbi < -0.15] = 0
    
    return mask

# --- 3. ANA İŞLEM ---
def main():
    # 🧹 TEMİZLİK: Eski verileri sil
    if os.path.exists(OUTPUT_DIR):
        print(f"🧹 Eski veri seti siliniyor: {OUTPUT_DIR}")
        shutil.rmtree(OUTPUT_DIR)
    else:
        print("📂 Klasör temiz, silinecek bir şey yok.")
    
    # Klasörleri Yeniden Oluştur
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(OUTPUT_DIR, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, split, 'masks'), exist_ok=True)

    print("🚀 Veri Seti Oluşturuluyor (BSI Destekli - Tüm Yıllar)...")
    total_patches = 0

    for year, base_path in BASE_DIRS.items():
        print(f"\n{year} Yılı İşleniyor...")
        
        # Dosyaları Bul
        path_r = find_band_path(base_path, "R10m", "_B04_10m.JP2")
        path_g = find_band_path(base_path, "R10m", "_B03_10m.JP2")
        path_b = find_band_path(base_path, "R10m", "_B02_10m.JP2")
        path_n = find_band_path(base_path, "R10m", "_B08_10m.JP2")
        path_s = find_band_path(base_path, "R20m", "_B11_20m.JP2") # SWIR (BSI için şart)

        if not all([path_r, path_g, path_b, path_n, path_s]):
            print(f" {year} için bazı bantlar eksik, bu yıl atlanıyor.")
            continue

        # Okuma
        with rasterio.open(path_r) as src: ref_shape = src.read(1).shape
        
        red   = read_and_resize(path_r, ref_shape)
        green = read_and_resize(path_g, ref_shape)
        blue  = read_and_resize(path_b, ref_shape)
        nir   = read_and_resize(path_n, ref_shape)
        swir  = read_and_resize(path_s, ref_shape)

        # Normalizasyon (0-1 arası)
        red, green, blue, nir, swir = red/10000.0, green/10000.0, blue/10000.0, nir/10000.0, swir/10000.0
        
        # Maske Üret
        print(f"   🧪 {year} Maskesi oluşturuluyor...")
        full_mask = create_final_mask(red, green, blue, nir, swir)

        # 5 Kanallı Görüntü (Model için: R, G, B, NIR, SWIR)
        full_image = np.dstack((red, green, blue, nir, swir)).astype('float32')
        full_image = np.clip(full_image, 0, 1)

        print("  Parçalanıyor ve Kaydediliyor...")
        h, w, _ = full_image.shape
        count = 0
        
        for i in range(0, h - PATCH_SIZE, PATCH_SIZE):
            for j in range(0, w - PATCH_SIZE, PATCH_SIZE):
                
                # Kes
                img_patch = full_image[i:i+PATCH_SIZE, j:j+PATCH_SIZE, :]
                mask_patch = full_mask[i:i+PATCH_SIZE, j:j+PATCH_SIZE]
                
                # SİYAH KARELERİ AT: Veri yoksa kaydetme
                if np.mean(img_patch) == 0: continue

                # BOŞ DENİZ/TOPRAK KARELERİNİ AZALT (Dengesiz veri olmasın diye):
                # Eğer karede neredeyse hiç bina yoksa (maske toplamı < 50 piksel)
                # Bunların %90'ını çöpe at. Model sadece boşluk öğrenmesin.
                if np.sum(mask_patch) < 50:
                    if random.random() > 0.10: continue

                # Train/Val/Test Dağıtımı
                rand = random.random()
                if rand < TRAIN_RATIO: split = 'train'
                elif rand < TRAIN_RATIO + VAL_RATIO: split = 'val'
                else: split = 'test'
                
                # Kaydet
                fname = f"{year}_patch_{i}_{j}.npy"
                np.save(os.path.join(OUTPUT_DIR, split, 'images', fname), img_patch)
                np.save(os.path.join(OUTPUT_DIR, split, 'masks', fname), mask_patch)
                
                count += 1
                total_patches += 1
                
        print(f"   {year} tamamlandı: {count} parça.")

    print(f"\nSÜPER! Toplam {total_patches} kaliteli parça üretildi.")
    print(f"Dosyalar: {os.path.abspath(OUTPUT_DIR)}")

if __name__ == "__main__":
    main()
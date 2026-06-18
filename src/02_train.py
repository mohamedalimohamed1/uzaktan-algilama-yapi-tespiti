import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

# --- AYARLAR ---
# Eğitim döngüsü sayısı (Hız için 5 yaptık, gerçek projede 50-100 yapılır)
EPOCHS = 5 
BATCH_SIZE = 8
LEARNING_RATE = 0.001

# Dosya Yolları (Preprocessing çıktısı olan klasörler)
IMAGE_DIR = r"./output/images"
MASK_DIR  = r"./output/masks"
MODEL_SAVE_PATH = r"./unet_model.pth"

# Cihaz Seçimi (Varsa GPU kullanır, yoksa CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Model şu cihazda eğitilecek: {device}")

# --- 1. VERİ SETİ SINIFI (Dataset Loader) ---
class ChangeDetectionDataset(Dataset):
    def __init__(self, image_paths, mask_paths):
        self.image_paths = image_paths
        self.mask_paths = mask_paths

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # Dosyayı yükle
        img = np.load(self.image_paths[idx])
        mask = np.load(self.mask_paths[idx])

        # PyTorch formatına çevir (Channel First: HxWxC -> CxHxW)
        # Görüntü: (256, 256, 4) -> (4, 256, 256)
        img = np.transpose(img, (2, 0, 1))
        # Maske: (256, 256) -> (1, 256, 256)
        mask = np.expand_dims(mask, axis=0)

        # Tensor'a çevir (Float32)
        return torch.from_numpy(img).float(), torch.from_numpy(mask).float()

# --- 2. MODEL MİMARİSİ (Basitleştirilmiş U-Net) [Cite: 28, 47] ---
class SimpleUNet(nn.Module):
    def __init__(self):
        super(SimpleUNet, self).__init__()
        
        # Encoder (Aşağı İniş - Özellik Çıkarma)
        # Giriş Kanalı 4 (R,G,B,NIR) -> Çıkış 32
        self.enc1 = self.conv_block(4, 32)
        self.enc2 = self.conv_block(32, 64)
        self.enc3 = self.conv_block(64, 128)
        
        self.pool = nn.MaxPool2d(2) # Boyutu yarıya düşürür

        # Bottleneck (En Alt Katman)
        self.bottleneck = self.conv_block(128, 256)

        # Decoder (Yukarı Çıkış - Harita Oluşturma)
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = self.conv_block(256, 128) # 256 çünkü (128 alttan + 128 soldan geliyor)
        
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = self.conv_block(128, 64)
        
        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = self.conv_block(64, 32)

        # Çıkış Katmanı (1 Kanal: İnşaat mı Değil mi?)
        self.final = nn.Conv2d(32, 1, kernel_size=1)

    def conv_block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.ReLU()
        )

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        p1 = self.pool(e1)
        
        e2 = self.enc2(p1)
        p2 = self.pool(e2)
        
        e3 = self.enc3(p2)
        p3 = self.pool(e3)

        # Bottleneck
        b = self.bottleneck(p3)

        # Decoder (Skip Connection ile birleştirme)
        d3 = self.up3(b)
        d3 = torch.cat((d3, e3), dim=1) # 128 + 128 birleşir
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat((d2, e2), dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat((d1, e1), dim=1)
        d1 = self.dec1(d1)

        return self.final(d1)

# --- 3. HAZIRLIK VE EĞİTİM DÖNGÜSÜ ---
def main():
    # Dosya listesini al
    all_files = os.listdir(IMAGE_DIR)
    # Sadece .npy olanları al (ne olur ne olmaz)
    all_files = [f for f in all_files if f.endswith('.npy')]
    
    if len(all_files) == 0:
        print("HATA: 'output/images' klasörü boş! Lütfen önce preprocessing.py çalıştırın.")
        return

    # Tam yolları oluştur
    image_paths = [os.path.join(IMAGE_DIR, f) for f in all_files]
    mask_paths  = [os.path.join(MASK_DIR, f) for f in all_files]

    # Veriyi Böl: %80 Eğitim, %20 Test
    train_imgs, val_imgs, train_masks, val_masks = train_test_split(image_paths, mask_paths, test_size=0.2, random_state=42)

    print(f"Toplam Veri: {len(all_files)}")
    print(f"Eğitim Seti: {len(train_imgs)} parça")
    print(f"Test Seti:   {len(val_imgs)} parça")

    # DataLoader oluştur
    train_ds = ChangeDetectionDataset(train_imgs, train_masks)
    val_ds   = ChangeDetectionDataset(val_imgs, val_masks)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    
    # Modeli Başlat
    model = SimpleUNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.BCEWithLogitsLoss() # İkili sınıflandırma (İnşaat 1 / Değil 0) için standart kayıp fonksiyonu

    print("--- EĞİTİM BAŞLIYOR ---")
    
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        
        for images, masks in train_loader:
            images = images.to(device)
            masks  = masks.to(device)

            # 1. Sıfırla
            optimizer.zero_grad()
            
            # 2. Tahmin Et
            outputs = model(images)
            
            # 3. Hatayı Hesapla
            loss = criterion(outputs, masks)
            
            # 4. Geriye Yayılım (Öğrenme)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{EPOCHS} -> Ortalama Kayıp (Loss): {avg_loss:.4f}")

    # Modeli Kaydet
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"--- EĞİTİM BİTTİ ---")
    print(f"Model başarıyla kaydedildi: {MODEL_SAVE_PATH}")
    print("Bu dosya (.pth), projenin 'sonuç ürünüdür'.")

if __name__ == "__main__":
    main()
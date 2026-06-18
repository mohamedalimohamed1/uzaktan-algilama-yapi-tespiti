import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model
import dash
from dash import dcc, html
import dash_bootstrap_components as dbc
from dash.dependencies import Input, Output
import plotly.graph_objects as go
import base64
from io import BytesIO
from PIL import Image

# --- 1. AYARLAR VE KLASÖR YOLLARI ---
# Script 'src' klasöründe çalıştığı için, veriler ve modeller bir üst dizinde (..) aranır.

# TEST Görüntüleri (Analiz için buradan seçeceğiz)
TEST_DIR_IMAGES = r"../output/dataset_unet/test/images"

# Tüm Veri Seti (Geçmiş yılları aramak için Train/Val/Test hepsine bakacağız)
FULL_DATA_DIR   = r"../output/dataset_unet"

# Eğitilmiş Model Dosyası (model_output klasöründe)
MODEL_PATH      = r"../model_output/models/insaat_tespit_modeli_best.h5"

# Eğitim Kayıtları/Logları (model_output klasöründe)
LOG_PATH        = r"../model_output/logs/training_log.csv"

# --- 2. MODEL METRİKLERİ VE YÜKLEME ---
def iou_score(y_true, y_pred):
    smooth = 1e-6
    y_true = tf.cast(y_true, tf.float32)
    y_pred_thresholded = tf.cast(y_pred > 0.5, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred_thresholded)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred_thresholded) - intersection
    return (intersection + smooth) / (union + smooth)

print(f"Model Yükleniyor... \n   Yol: {os.path.abspath(MODEL_PATH)}")
if os.path.exists(MODEL_PATH):
    try:
        model = load_model(MODEL_PATH, custom_objects={'iou_score': iou_score})
        print(" Yapay Zeka Modeli Başarıyla Yüklendi!")
    except Exception as e:
        print(f"HATA: Model dosyası bozuk veya uyumsuz! \n{e}")
        model = None
else:
    print(f"HATA: Model dosyası bulunamadı! Lütfen yolu kontrol edin.")
    model = None

# --- 3. YARDIMCI FONKSİYONLAR ---

def find_2015_match(filename_2025):
    """
    Seçilen '2025_patch_X_Y.npy' dosyasının '2015_patch_X_Y.npy' eşleniğini bulur.
    """
    parts = filename_2025.split('_') 
    if len(parts) < 4: return None

    # parts[0]=2025, parts[1]=patch, parts[2]=0, parts[3]=0.npy
    suffix = f"_{parts[1]}_{parts[2]}_{parts[3]}" 
    target_2015 = f"2015{suffix}"
    
    # Train, Val ve Test klasörlerinin hepsine bak
    for split in ['test', 'train', 'val']:
        search_path = os.path.join(FULL_DATA_DIR, split, 'images')
        if not os.path.exists(search_path): continue
        
        if target_2015 in os.listdir(search_path):
            return os.path.join(search_path, target_2015)
            
    return None # Bulunamazsa

def numpy_to_b64(img_array, mode="RGB", overlay_mask=False):
    """Numpy array'i HTML resim formatına çevirir."""
    if img_array.max() <= 1.0:
        img_array = (img_array * 255).astype(np.uint8)
    else:
        img_array = img_array.astype(np.uint8)

    if overlay_mask:
        # Şeffaf Kırmızı Maske
        im = Image.fromarray(img_array, mode='L').convert("RGBA")
        data = np.array(im)
        red, green, blue, alpha = data.T
        areas = (red > 100) 
        data[..., 0][areas.T] = 255 # R (Kırmızı)
        data[..., 1][areas.T] = 0   # G
        data[..., 2][areas.T] = 0   # B
        data[..., 3][areas.T] = 150 # Alpha (Yarı şeffaf)
        im = Image.fromarray(data)
    else:
        im = Image.fromarray(img_array, mode=mode)

    buffer = BytesIO()
    im.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"

def analyze_random_sample():
    """TEST klasöründen rastgele bir 2025 verisi çeker ve analiz eder."""
    if not os.path.exists(TEST_DIR_IMAGES):
        print(f"Klasör bulunamadı: {TEST_DIR_IMAGES}")
        return None
        
    all_2025_files = [f for f in os.listdir(TEST_DIR_IMAGES) if f.startswith('2025') and f.endswith('.npy')]
    
    if not all_2025_files: 
        print("Test klasöründe 2025 verisi bulunamadı! (Belki sadece 2015/2020 vardır?)")
        all_files = [f for f in os.listdir(TEST_DIR_IMAGES) if f.endswith('.npy')]
        if not all_files: return None
        selected_file = random.choice(all_files)
    else:
        selected_file = random.choice(all_2025_files)
    
    # 1. 2025 Görüntüsünü Yükle
    path_2025 = os.path.join(TEST_DIR_IMAGES, selected_file)
    img_2025_raw = np.load(path_2025) 
    img_2025_rgb = np.clip(img_2025_raw[:, :, 0:3] * 3.5, 0, 1) 
    
    # 2. 2015 Eşleşmesini Bul
    path_2015 = find_2015_match(selected_file)
    if path_2015:
        img_2015_raw = np.load(path_2015)
        img_2015_rgb = np.clip(img_2015_raw[:, :, 0:3] * 3.5, 0, 1)
        year_text = "2015 (Geçmiş)"
    else:
        img_2015_rgb = np.zeros((256, 256, 3)) 
        year_text = "2015 Verisi Bulunamadı"

    # 3. Model Tahmini (2025 Üzerinde)
    if model:
        input_tensor = np.expand_dims(img_2025_raw, axis=0) 
        pred_prob = model.predict(input_tensor)[0, :, :, 0] 
        pred_mask = (pred_prob > 0.5).astype(np.uint8)
        conf_score = np.max(pred_prob)
    else:
        pred_mask = np.zeros((256, 256), dtype=np.uint8)
        conf_score = 0.0

    ratio = (np.sum(pred_mask) / pred_mask.size) * 100
    
    return {
        "filename": selected_file,
        "past_text": year_text,
        "img_past": img_2015_rgb,
        "img_current": img_2025_rgb,
        "mask": pred_mask,
        "ratio": ratio,
        "conf": conf_score
    }

# --- 4. DASHBOARD ARAYÜZÜ ---
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.CYBORG], title="AI İnşaat Analizi")

tab_analysis = dbc.Container([
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4("📡 Analiz Kontrol", className="text-info"),
                    html.P("Test veri setinden (2025) rastgele bir bölge seçilir ve 2015 yılı ile kıyaslanır."),
                    dbc.Button("YENİ BÖLGE TARA", id="btn-scan", color="primary", size="lg", className="w-100 mb-3"),
                    html.Hr(),
                    html.H6("Dosya Adı:", className="text-muted"),
                    html.Small(id="txt-filename", className="text-white"),
                    html.H6("Yapay Zeka Güveni:", className="text-muted mt-2"),
                    html.H4(id="txt-conf", className="text-success")
                ])
            ], className="h-100 shadow")
        ], width=3),
        
        dbc.Col([
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader(id="header-past", children="Geçmiş (2015)"),
                        dbc.CardBody(html.Img(id="img-past", style={"width": "100%", "borderRadius": "4px"}))
                    ])
                ], width=4),
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Güncel (2025) - Test Verisi"),
                        dbc.CardBody(html.Img(id="img-current", style={"width": "100%", "borderRadius": "4px"}))
                    ])
                ], width=4),
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("AI Tespit Sonucu (Kırmızı: İnşaat)"),
                        dbc.CardBody(html.Img(id="img-mask", style={"width": "100%", "borderRadius": "4px", "border": "2px solid red"}))
                    ], color="dark", inverse=True)
                ], width=4),
            ], className="mb-4"),
            
            dbc.Row([
                dbc.Col([
                    dbc.Alert([
                        html.H4("Değişim Analizi", className="alert-heading"),
                        html.P(id="txt-analysis-desc"),
                        html.Hr(),
                        html.H2(id="txt-ratio", className="text-center text-danger")
                    ], color="dark", style={"border": "1px solid #555"})
                ], width=12)
            ])
        ], width=9)
    ], className="mt-4")
], fluid=True)

# Sekme 2: Performans Grafikleri
def get_performance_graphs():
    if not os.path.exists(LOG_PATH):
        return html.Div(f"Log dosyası bulunamadı: {LOG_PATH}\nLütfen yolu kontrol edin.", className="text-danger p-5")
    
    try:
        df = pd.read_csv(LOG_PATH)
    except:
        return html.Div("Log dosyası okunamadı.", className="text-danger")
    
    # Grafik 1: Loss
    fig_loss = go.Figure()
    fig_loss.add_trace(go.Scatter(x=df['epoch'], y=df['loss'], mode='lines', name='Eğitim Kaybı (Train Loss)'))
    fig_loss.add_trace(go.Scatter(x=df['epoch'], y=df['val_loss'], mode='lines', name='Doğrulama Kaybı (Val Loss)'))
    fig_loss.update_layout(title='Model Hata Oranı (Loss)', template='plotly_dark', xaxis_title='Epoch', yaxis_title='Loss')
    
    # Grafik 2: IoU Score
    fig_iou = go.Figure()
    fig_iou.add_trace(go.Scatter(x=df['epoch'], y=df['iou_score'], mode='lines', name='Eğitim Başarısı (Train IoU)'))
    fig_iou.add_trace(go.Scatter(x=df['epoch'], y=df['val_iou_score'], mode='lines', name='Doğrulama Başarısı (Val IoU)', line=dict(color='green', width=3)))
    fig_iou.update_layout(title='Model Doğruluk Skoru (IoU)', template='plotly_dark', xaxis_title='Epoch', yaxis_title='IoU Score')
    
    return dbc.Container([
        dbc.Row([
            dbc.Col(dcc.Graph(figure=fig_iou), width=6),
            dbc.Col(dcc.Graph(figure=fig_loss), width=6)
        ], className="mt-4"),
        html.H5("Son Eğitim Kayıtları", className="mt-4 text-white"),
        # DÜZELTME 1: dark=True yerine color="dark" yapıldı
        dbc.Table.from_dataframe(df.tail(5), striped=True, bordered=True, hover=True, color="dark")
    ], fluid=True)

app.layout = html.Div([
    dbc.NavbarSimple(
        brand="🛡️ AI Sentinel: Kocaeli Yapılaşma Takip Sistemi",
        brand_href="#",
        color="dark",
        dark=True,
    ),
    dbc.Tabs([
        dbc.Tab(tab_analysis, label="🛰️ Canlı Değişim Analizi (2015-2025)", tab_id="tab-1"),
        dbc.Tab(get_performance_graphs(), label="📈 Model & Eğitim Logları", tab_id="tab-2"),
    ], active_tab="tab-1", className="mt-2")
])

@app.callback(
    [Output("img-past", "src"), Output("img-current", "src"), Output("img-mask", "src"),
     Output("header-past", "children"), Output("txt-filename", "children"),
     Output("txt-conf", "children"), Output("txt-ratio", "children"), Output("txt-analysis-desc", "children")],
    [Input("btn-scan", "n_clicks")]
)
def update_dashboard(n):
    data = analyze_random_sample()
    
    if data is None:
        return dash.no_update
    
    src_past = numpy_to_b64(data["img_past"])
    src_curr = numpy_to_b64(data["img_current"])
    src_mask = numpy_to_b64(data["mask"], overlay_mask=True)
    
    conf_text = f"%{data['conf']*100:.1f}"
    ratio_text = f"%{data['ratio']:.2f} İnşaat Yoğunluğu"
    desc = f"Seçilen bölge ({data['filename']}) üzerinde yapılan analizde, 2025 yılı itibariyle alanın %{data['ratio']:.1f}'inin yapılaşmış olduğu tespit edilmiştir."
    
    return src_past, src_curr, src_mask, data['past_text'], data['filename'], conf_text, ratio_text, desc

if __name__ == '__main__':
    print("Dashboard Başlatılıyor...")
    app.run(debug=True, port=8050)
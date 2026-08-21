import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageOps
import io
import os

# --- SETTING TAMPILAN ---
st.set_page_config(page_title="PHOTOBOOTH PRO", layout="wide")
st.markdown("""
<style>
    .stApp { background-color: #f0f2f6; }
    .stButton>button { width: 100%; border-radius: 10px; font-weight: bold; background: #4A90E2; color: white; }
</style>
""", unsafe_allow_html=True)

# --- FUNGSI UTAMA (MAGIC) ---
def process_pro(frame_cv, photos):
    # Deteksi warna hijau
    hsv = cv2.cvtColor(frame_cv, cv2.COLOR_BGR2HSV)
    lower_green = np.array([35, 50, 50])
    upper_green = np.array([85, 255, 255])
    mask = cv2.inRange(hsv, lower_green, upper_green)
    
    # Cari lubang (hanya yang besar, rumput/hiasan hijau diabaikan)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        if cv2.contourArea(c) > 3000: # FILTER: Rumput kecil diabaikan
            x, y, w, h = cv2.boundingRect(c)
            boxes.append((x, y, w, h))
            
    # Sortir dari Kiri-Atas ke Kanan-Bawah
    boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
    
    # Buat foto grid
    photo_layer = np.zeros_like(frame_cv)
    for i, (x, y, w, h) in enumerate(boxes):
        if i < len(photos):
            p = photos[i].convert("RGB")
            p = ImageOps.fit(p, (w, h), Image.Resampling.LANCZOS)
            p_cv = cv2.cvtColor(np.array(p), cv2.COLOR_RGB2BGR)
            photo_layer[y:y+h, x:x+w] = p_cv
            
    # KUNCI: Foto cuma muncul di area hijau, frame di atas foto
    mask_3d = cv2.merge([mask, mask, mask])
    photo_clipped = cv2.bitwise_and(photo_layer, mask_3d)
    frame_no_green = cv2.bitwise_and(frame_cv, cv2.bitwise_not(mask_3d))
    
    final = cv2.add(frame_no_green, photo_clipped)
    return Image.fromarray(cv2.cvtColor(final, cv2.COLOR_BGR2RGB))

# --- UI (TAHAPAN) ---
st.title("📸 PHOTOBOOTH PRO")
step = st.radio("Pilih Tahapan:", ["1. Pilih Frame", "2. Upload Foto", "3. Hasil"], horizontal=True)

if 'selected_frame' not in st.session_state: st.session_state.selected_frame = None
if 'photos' not in st.session_state: st.session_state.photos = []

if step == "1. Pilih Frame":
    st.subheader("Pilih Frame:")
    # Otomatis cari file gambar di folder (frame1.png, frame2.jpg, dll)
    files = [f for f in os.listdir('.') if f.lower().startswith("frame") and f.lower().endswith(('.png', '.jpg'))]
    for f in files:
        if st.button(f"Pilih {f}"):
            st.session_state.selected_frame = f
            st.success(f"Frame {f} terpilih!")

elif step == "2. Upload Foto":
    st.subheader("Upload Foto:")
    up_files = st.file_uploader("Pilih 4 foto sekaligus:", accept_multiple_files=True)
    if up_files:
        st.session_state.photos = [Image.open(f) for f in up_files]
        st.write(f"Sudah ada {len(st.session_state.photos)} foto.")

elif step == "3. Hasil":
    if st.session_state.selected_frame and st.session_state.photos:
        if st.button("PROSES FOTO"):
            frame_cv = cv2.imread(st.session_state.selected_frame)
            res = process_pro(frame_cv, st.session_state.photos)
            st.image(res, use_container_width=True)
            
            # Download
            buf = io.BytesIO()
            res.save(buf, format="PNG")
            st.download_button("DOWNLOAD HASIL", buf.getvalue(), "hasil.png", "image/png")
    else:
        st.error("Pilih frame dan upload foto dulu di tahap 1 & 2!")

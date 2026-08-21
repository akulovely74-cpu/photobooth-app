import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageEnhance
import os
import io

st.set_page_config(page_title="PHOTOBOOTH", layout="wide")

st.markdown("""
<style>
    .stApp { background-color: #FFFFFF !important; color: #000000 !important; }
    .stButton>button { background-color: #4A90E2 !important; color: white !important; border-radius: 8px; font-weight: bold; border: none; width: 100%; }
    .stDownloadButton>button { background-color: #27AE60 !important; color: white !important; border-radius: 8px; font-weight: bold; border: none; width: 100%; }
</style>
""", unsafe_allow_html=True)

if 'selected_frame' not in st.session_state: st.session_state.selected_frame = ""
if 'captured_photos' not in st.session_state: st.session_state.captured_photos = []

step = st.radio("TAHAPAN:", ["1. PILIH FRAME", "2. AMBIL FOTO", "3. FILTER & HASIL"], horizontal=True)

def replace_green_screen(frame_path, photos, filter_type):
    frame_cv = cv2.imread(frame_path)
    if frame_cv is None: return None
    
    hsv = cv2.cvtColor(frame_cv, cv2.COLOR_BGR2HSV)
    
    # Deteksi warna hijau yang lebih luas
    lower_green = np.array([30, 30, 30])
    upper_green = np.array([90, 255, 255])
    
    mask = cv2.inRange(hsv, lower_green, upper_green)
    
    # Mencari area kotak
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter area (menghapus noise kecil)
    valid_boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w > 50 and h > 50: # Minimal ukuran kotak
            valid_boxes.append((x, y, w, h))
    
    # Urutkan berdasarkan posisi (Kiri-Kanan, Atas-Bawah)
    valid_boxes = sorted(valid_boxes, key=lambda b: (b[1], b[0]))
    
    result = frame_cv.copy()
    
    for idx, (x, y, w, h) in enumerate(valid_boxes):
        if idx < len(photos):
            # Proses Filter
            img = photos[idx].convert("RGB")
            if filter_type == "Vintage":
                img = ImageEnhance.Color(img).enhance(0.8)
            elif filter_type == "Black & White":
                img = ImageOps.grayscale(img).convert("RGB")
            
            photo_resized = ImageOps.fit(img, (w, h), Image.Resampling.LANCZOS)
            photo_cv = cv2.cvtColor(np.array(photo_resized), cv2.COLOR_RGB2BGR)
            
            # Tempel foto
            result[y:y+h, x:x+w] = photo_cv
            
    return Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))

# --- UI ---
if step == "1. PILIH FRAME":
    frame_files = sorted([os.path.join(r, f) for r, _, fs in os.walk(".") if ".git" not in r for f in fs if f.lower().startswith("frame") and f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    cols = st.columns(2)
    for idx, f_path in enumerate(frame_files):
        with cols[idx % 2]:
            st.image(f_path)
            if st.button(f"Pilih Frame {idx+1}", key=f"b{idx}"):
                st.session_state.selected_frame = f_path
                st.success("Frame Terpilih!")

elif step == "2. AMBIL FOTO":
    source = st.radio("Metode:", ["Upload Galeri", "Kamera"], horizontal=True)
    if source == "Upload Galeri":
        files = st.file_uploader("Upload 4 foto:", accept_multiple_files=True)
        if files and st.button("Simpan"):
            st.session_state.captured_photos = [Image.open(f) for f in files[:4]]
            st.rerun()
    else:
        cam = st.camera_input("Ambil")
        if cam and st.button("Simpan"):
            st.session_state.captured_photos.append(Image.open(cam))
            st.rerun()
    st.write(f"Tersimpan: {len(st.session_state.captured_photos)}/4")
    if st.button("Reset"): st.session_state.captured_photos = []; st.rerun()

elif step == "3. FILTER & HASIL":
    if len(st.session_state.captured_photos) > 0:
        filter_opt = st.selectbox("Filter:", ["Normal", "Vintage", "Black & White"])
        final = replace_green_screen(st.session_state.selected_frame, st.session_state.captured_photos, filter_opt)
        st.image(final)

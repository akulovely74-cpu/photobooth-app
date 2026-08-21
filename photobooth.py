import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageEnhance
import os
import io

st.set_page_config(page_title="PHOTOBOOTH", layout="wide")

# --- CSS ---
st.markdown("""<style>
    .stApp { background-color: #FFFFFF !important; }
    .stButton>button { background-color: #4A90E2 !important; color: white !important; }
</style>""", unsafe_allow_html=True)

st.title("📸 PHOTOBOOTH")

# Inisialisasi Session
if 'selected_frame_path' not in st.session_state: st.session_state.selected_frame_path = None
if 'captured_photos' not in st.session_state: st.session_state.captured_photos = []

# --- FUNGSI PROSES ---
def apply_filter(img, filter_type):
    if filter_type == "Vintage":
        img = ImageEnhance.Color(img).enhance(0.8)
        img = ImageEnhance.Contrast(img).enhance(1.1)
    elif filter_type == "Black & White":
        img = ImageOps.grayscale(img).convert("RGB")
    return img

def replace_green_screen(frame_path, photos, filter_type):
    frame_cv = cv2.imread(frame_path)
    hsv = cv2.cvtColor(frame_cv, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255))
    kernel = np.ones((3,3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = sorted([cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 1000], key=lambda b: (b[1] // 80, b[0]))
    
    result = frame_cv.copy()
    for idx, (x, y, w, h) in enumerate(valid_contours[:4]):
        if idx < len(photos):
            photo = ImageOps.fit(apply_filter(photos[idx], filter_type), (w, h), Image.Resampling.LANCZOS)
            photo_cv = cv2.cvtColor(np.array(photo), cv2.COLOR_RGB2BGR)
            sub_mask = mask[y:y+h, x:x+w]
            mask_3d = cv2.merge([sub_mask, sub_mask, sub_mask])
            result[y:y+h, x:x+w] = np.where(mask_3d > 0, photo_cv, result[y:y+h, x:x+w])
    return Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))

# --- TAHAPAN ---
step = st.radio("PILIH TAHAPAN:", ["1. PILIH FRAME", "2. AMBIL/UPLOAD FOTO", "3. HASIL"], horizontal=True)

# TAHAP 1: PILIH FRAME (AUTO SCAN FOLDER)
if step == "1. PILIH FRAME":
    st.subheader("🎨 Pilih Frame")
    folder_path = "frames"
    if not os.path.exists(folder_path): os.makedirs(folder_path)
    
    files = [f for f in os.listdir(folder_path) if f.lower().startswith("frame") and f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if not files:
        st.error(f"Folder 'frames' kosong! Masukkan minimal satu gambar diawali kata 'frame' ke dalam folder '{folder_path}'")
    else:
        # Pilih pakai Radio Button (lebih bersih)
        selected = st.radio("Pilih frame yang ingin digunakan:", files)
        st.session_state.selected_frame_path = os.path.join(folder_path, selected)
        st.image(st.session_state.selected_frame_path, width=300)
        st.success(f"Frame {selected} dipilih!")

# TAHAP 2: AMBIL FOTO
elif step == "2. AMBIL/UPLOAD FOTO":
    st.subheader("📸 Ambil atau Upload Foto")
    col1, col2 = st.columns(2)
    with col1:
        st.write("📷 **Kamera Langsung**")
        cam = st.camera_input("Ambil")
        if cam: st.session_state.captured_photos.append(Image.open(cam))
    with col2:
        st.write("📁 **Upload Galeri**")
        files = st.file_uploader("Upload 4 foto:", accept_multiple_files=True)
        if files and st.button("Simpan Foto Galeri"):
            st.session_state.captured_photos = [Image.open(f) for f in files]
    
    st.write(f"Foto terkumpul: {len(st.session_state.captured_photos)}/4")
    if st.button("Reset Foto"): st.session_state.captured_photos = []

# TAHAP 3: HASIL
elif step == "3. HASIL":
    if not st.session_state.selected_frame_path or len(st.session_state.captured_photos) < 4:
        st.warning("Pastikan Frame terpilih dan 4 foto sudah diupload!")
    else:
        filt = st.selectbox("Filter", ["Normal", "Vintage", "Black & White"])
        if st.button("PROSES GAMBAR"):
            final = replace_green_screen(st.session_state.selected_frame_path, st.session_state.captured_photos, filt)
            st.image(final)
            buf = io.BytesIO()
            final.save(buf, format="PNG")
            st.download_button("DOWNLOAD", buf.getvalue(), "hasil.png")

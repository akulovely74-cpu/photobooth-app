import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageEnhance
import os
import io

# --- SETTING APLIKASI ---
st.set_page_config(page_title="PHOTOBOOTH", layout="wide")

# CSS: Styling agar tampilan bersih & profesional
st.markdown("""
<style>
    .stApp { background-color: #FFFFFF !important; color: #000000 !important; }
    .title-text { text-align: center; font-size: 35px; font-weight: bold; color: #333333; margin-bottom: 20px; }
    .stButton>button { background-color: #4A90E2 !important; color: white !important; border-radius: 8px; width: 100%; font-weight: bold; }
    .stDownloadButton>button { background-color: #27AE60 !important; color: white !important; border-radius: 8px; width: 100%; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='title-text'>📸 PHOTOBOOTH PRO</div>", unsafe_allow_html=True)

# Session State untuk menyimpan data sementara
if 'selected_frame' not in st.session_state: st.session_state.selected_frame = ""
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
    if frame_cv is None: return None
        
    hsv = cv2.cvtColor(frame_cv, cv2.COLOR_BGR2HSV)
    
    # RENTANG HIJAU (Disesuaikan untuk gradasi frame kamu)
    lower_green = np.array([30, 30, 30])
    upper_green = np.array([90, 255, 255])
    
    mask = cv2.inRange(hsv, lower_green, upper_green)
    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Filter kontur yang luas agar tidak salah ambil bagian frame
    valid_contours = [c for c in contours if cv2.contourArea(c) > 2000]
    bounding_boxes = sorted([cv2.boundingRect(c) for c in valid_contours], key=lambda b: (b[1] // 80, b[0]))
    
    result = frame_cv.copy()
    
    for idx, (x, y, w, h) in enumerate(bounding_boxes):
        if idx < len(photos) and idx < 4:
            photo = apply_filter(photos[idx], filter_type)
            photo_resized = ImageOps.fit(photo, (w, h), Image.Resampling.LANCZOS)
            photo_cv = cv2.cvtColor(np.array(photo_resized), cv2.COLOR_RGB2BGR)
            
            sub_frame = result[y:y+h, x:x+w]
            sub_mask = mask[y:y+h, x:x+w]
            mask_3d = cv2.merge([sub_mask, sub_mask, sub_mask])
            
            result[y:y+h, x:x+w] = np.where(mask_3d > 0, photo_cv, sub_frame)

    return Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))

# --- TAHAPAN ---
step = st.radio("PILIH TAHAPAN:", ["1. PILIH FRAME", "2. AMBIL/UPLOAD FOTO", "3. HASIL"], horizontal=True)

# TAHAP 1
if step == "1. PILIH FRAME":
    st.subheader("🎨 Pilih Design Frame")
    # Scan file gambar di folder tempat script ini berada
    files = [f for f in os.listdir(".") if f.lower().startswith("frame") and f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if not files:
        st.warning("⚠️ Tidak ditemukan file gambar diawali kata 'frame'. Masukkan file frame ke folder ini.")
    else:
        selected = st.radio("Daftar Frame:", files)
        st.session_state.selected_frame = selected
        st.image(selected, width=300)
        st.success(f"Frame {selected} dipilih!")

# TAHAP 2
elif step == "2. AMBIL/UPLOAD FOTO":
    st.subheader("📸 Ambil atau Upload 4 Foto")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("📷 **Kamera**")
        cam = st.camera_input("Ambil Foto")
        if cam and len(st.session_state.captured_photos) < 4:
            st.session_state.captured_photos.append(Image.open(cam))
            
    with col2:
        st.write("📁 **Upload**")
        files = st.file_uploader("Upload 4 foto sekaligus:", accept_multiple_files=True)
        if files and st.button("Simpan Foto Galeri"):
            st.session_state.captured_photos = [Image.open(f) for f in files]
    
    st.write(f"Foto terkumpul: {len(st.session_state.captured_photos)}/4")
    if st.button("🔄 Reset Foto"): st.session_state.captured_photos = []

# TAHAP 3
elif step == "3. HASIL":
    if not st.session_state.selected_frame or len(st.session_state.captured_photos) < 4:
        st.warning("⚠️ Pilih Frame (Tahap 1) dan Upload 4 Foto (Tahap 2) dulu!")
    else:
        filt = st.selectbox("Filter", ["Normal", "Vintage", "Black & White"])
        if st.button("🚀 PROSES GAMBAR"):
            with st.spinner("Sedang memproses..."):
                final = replace_green_screen(st.session_state.selected_frame, st.session_state.captured_photos, filt)
            if final:
                st.image(final)
                buf = io.BytesIO()
                final.save(buf, format="PNG")
                st.download_button("📥 DOWNLOAD HASIL", buf.getvalue(), "hasil_photobooth.png")
            else:
                st.error("Gagal memproses frame. Pastikan warna hijau di frame terlihat jelas.")

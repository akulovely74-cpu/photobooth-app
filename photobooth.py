import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageOps
import io
import os

st.set_page_config(page_title="PHOTOBOOTH PRO", layout="wide")

# --- STYLE TAMPILAN ---
st.markdown("""
<style>
    .stApp { background-color: #FFFFFF !important; color: #000000 !important; }
    .stButton>button { background-color: #4A90E2 !important; color: white !important; border-radius: 8px; font-weight: bold; width: 100%; }
    .stDownloadButton>button { background-color: #27AE60 !important; color: white !important; border-radius: 8px; font-weight: bold; width: 100%; }
</style>
""", unsafe_allow_html=True)

st.title("📸 PHOTOBOOTH PRO")

# --- SIMPAN SESSION ---
if 'selected_frame_path' not in st.session_state:
    st.session_state.selected_frame_path = None
if 'user_photos' not in st.session_state:
    st.session_state.user_photos = []

# --- MENU TAHAPAN (BALIK LAGI) ---
step = st.radio("Pilih Tahapan:", ["1. Pilih Frame", "2. Upload Foto", "3. Hasil"], horizontal=True)

# --- SIDEBAR PENGATUR GREEN SCREEN ---
st.sidebar.title("⚙️ Setelan Sensitivitas Hijau")
st.sidebar.caption("Atur ini kalau hasil fotonya masih menutupi hiasan!")
h_min = st.sidebar.slider("Hijau Min (H min)", 0, 180, 35)
h_max = st.sidebar.slider("Hijau Max (H max)", 0, 180, 85)

# --- TAHAP 1: PILIH FRAME ---
if step == "1. Pilih Frame":
    st.subheader("🎨 Pilih Frame yang Tersedia:")
    
    # Otomatis baca semua gambar frame di folder GitHub
    frame_files = sorted([f for f in os.listdir('.') if f.lower().startswith("frame") and f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    if not frame_files:
        st.warning("Tidak ada file frame yang diawali nama 'frame' di folder! Kamu juga bisa upload frame manual di bawah ini:")
        uploaded_frame = st.file_uploader("Upload Frame Manual:", type=['png', 'jpg', 'jpeg'])
        if uploaded_frame:
            st.session_state.selected_frame_path = uploaded_frame
            st.success("Frame manual berhasil dipilih!")
    else:
        cols = st.columns(2)
        for idx, f_path in enumerate(frame_files):
            with cols[idx % 2]:
                st.image(f_path, use_container_width=True)
                if st.button(f"Gunakan Frame {idx+1}", key=f"btn_f_{idx}"):
                    st.session_state.selected_frame_path = f_path
                    st.success(f"Frame {f_path} berhasil dipilih! Lanjut ke Tahap 2.")

# --- TAHAP 2: UPLOAD FOTO ---
elif step == "2. Upload Foto":
    st.subheader("📸 Upload Foto Kamu:")
    files = st.file_uploader("Pilih foto-foto dari galeri (Bisa pilih banyak):", type=['png', 'jpg', 'jpeg'], accept_multiple_files=True)
    
    if files:
        if st.button("Simpan Foto"):
            st.session_state.user_photos = [Image.open(f) for f in files]
            st.success(f"{len(st.session_state.user_photos)} foto berhasil disimpan!")
            
    st.write(f"Total foto tersimpan: **{len(st.session_state.user_photos)} foto**")

# --- TAHAP 3: HASIL & MASKING PRESISI ---
elif step == "3. Hasil":
    st.subheader("🖼️ Hasil Photobooth:")
    
    if st.session_state.selected_frame_path and len(st.session_state.user_photos) > 0:
        if st.button("PROSES GAMBAR SEKARANG"):
            # Load Frame
            if isinstance(st.session_state.selected_frame_path, str):
                frame = cv2.imread(st.session_state.selected_frame_path)
            else:
                bytes_data = np.asarray(bytearray(st.session_state.selected_frame_path.read()), dtype=np.uint8)
                frame = cv2.imdecode(bytes_data, 1)
                
            h, w, _ = frame.shape
            
            # Deteksi Hijau
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, (h_min, 40, 40), (h_max, 255, 255))
            
            # Cari Lubang
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 1000]
            boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
            
            # Buat Canvas Foto
            photo_layer = np.zeros((h, w, 3), dtype=np.uint8)
            photos = st.session_state.user_photos
            
            for i, (bx, by, bw, bh) in enumerate(boxes):
                if i < len(photos):
                    p = photos[i].convert("RGB")
                    p = ImageOps.fit(p, (bw, bh), Image.Resampling.LANCZOS)
                    p_cv = cv2.cvtColor(np.array(p), cv2.COLOR_RGB2BGR)
                    photo_layer[by:by+bh, bx:bx+bw] = p_cv
            
            # PEMOTONGAN PRESISI (FOTO TIDAK MELEBER)
            mask_3d = cv2.merge([mask, mask, mask])
            photo_clipped = cv2.bitwise_and(photo_layer, mask_3d)
            frame_no_green = cv2.bitwise_and(frame, cv2.bitwise_not(mask_3d))
            
            final = cv2.add(frame_no_green, photo_clipped)
            final_pil = Image.fromarray(cv2.cvtColor(final, cv2.COLOR_BGR2RGB))
            
            st.image(final_pil, use_container_width=True)
            
            # Download Button
            buf = io.BytesIO()
            final_pil.save(buf, format="PNG")
            st.download_button("📥 DOWNLOAD HASIL", buf.getvalue(), "photobooth_pro.png", "image/png")
    else:
        st.error("Pilih Frame dulu di Tahap 1 DAN Upload Foto di Tahap 2!")

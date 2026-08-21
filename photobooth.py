import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageOps
import io

st.set_page_config(page_title="PHOTOBOOTH FIX", layout="wide")

st.markdown("""
<style>
    .stApp { background-color: #FFFFFF !important; color: #000000 !important; }
    .stButton>button { background-color: #4A90E2 !important; color: white !important; border-radius: 8px; font-weight: bold; width: 100%; }
    .stDownloadButton>button { background-color: #27AE60 !important; color: white !important; border-radius: 8px; font-weight: bold; width: 100%; }
</style>
""", unsafe_allow_html=True)

st.title("📸 PHOTOBOOTH PRO")

# Sidebar Pengatur
st.sidebar.title("⚙️ Setelan Sensitivitas Hijau")
h_min = st.sidebar.slider("Hijau Min (H min)", 0, 180, 35)
h_max = st.sidebar.slider("Hijau Max (H max)", 0, 180, 85)

# Input Upload
frame_file = st.file_uploader("1. Upload Frame Green Screen (PNG/JPG):", type=['png', 'jpg', 'jpeg'])
photo_files = st.file_uploader("2. Upload Foto-foto Kamu:", type=['png', 'jpg', 'jpeg'], accept_multiple_files=True)

if frame_file and photo_files:
    if st.button("PROSES FOTO SEKARANG"):
        # Baca Frame
        frame_bytes = np.asarray(bytearray(frame_file.read()), dtype=np.uint8)
        frame = cv2.imdecode(frame_bytes, 1)
        h, w, _ = frame.shape
        
        # Deteksi Hijau
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (h_min, 40, 40), (h_max, 255, 255))
        
        # Cari Lubang
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 1000]
        boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
        
        # Tempel Foto
        photo_layer = np.zeros((h, w, 3), dtype=np.uint8)
        photos = [Image.open(f) for f in photo_files]
        
        for i, (bx, by, bw, bh) in enumerate(boxes):
            if i < len(photos):
                p = photos[i].convert("RGB")
                p = ImageOps.fit(p, (bw, bh), Image.Resampling.LANCZOS)
                p_cv = cv2.cvtColor(np.array(p), cv2.COLOR_RGB2BGR)
                photo_layer[by:by+bh, bx:bx+bw] = p_cv
        
        # Potong Presisi (Foto tidak meleber ke luar)
        mask_3d = cv2.merge([mask, mask, mask])
        photo_clipped = cv2.bitwise_and(photo_layer, mask_3d)
        frame_no_green = cv2.bitwise_and(frame, cv2.bitwise_not(mask_3d))
        
        final = cv2.add(frame_no_green, photo_clipped)
        final_pil = Image.fromarray(cv2.cvtColor(final, cv2.COLOR_BGR2RGB))
        
        # Tampilkan
        st.image(final_pil, use_container_width=True)
        
        # Download
        buf = io.BytesIO()
        final_pil.save(buf, format="PNG")
        st.download_button("📥 DOWNLOAD HASIL", buf.getvalue(), "hasil_photobooth.png", "image/png")

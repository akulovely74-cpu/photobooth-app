import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageOps
import io

st.set_page_config(page_title="PHOTOBOOTH", layout="wide")

st.markdown("""
<style>
    .stApp { background-color: #FFFFFF !important; color: #000000 !important; }
    .stButton>button { background-color: #4A90E2 !important; color: white !important; border-radius: 8px; font-weight: bold; width: 100%; }
    .stDownloadButton>button { background-color: #27AE60 !important; color: white !important; border-radius: 8px; font-weight: bold; width: 100%; }
</style>
""", unsafe_allow_html=True)

st.title("📸 PHOTOBOOTH AMAN")

# Upload Frame & Foto Langsung dari HP
frame_file = st.file_uploader("1. Upload Frame Green Screen (PNG/JPG):", type=['png', 'jpg', 'jpeg'])
photo_files = st.file_uploader("2. Upload Foto-foto Kamu:", type=['png', 'jpg', 'jpeg'], accept_multiple_files=True)

if frame_file and photo_files:
    if st.button("PROSES FOTO SEKARANG"):
        # Read Frame
        frame_bytes = np.asarray(bytearray(frame_file.read()), dtype=np.uint8)
        frame = cv2.imdecode(frame_bytes, 1)
        
        # Read Photos
        photos = [Image.open(f) for f in photo_files]
        
        # Deteksi Warna Hijau
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_green = np.array([35, 50, 50])
        upper_green = np.array([85, 255, 255])
        mask = cv2.inRange(hsv, lower_green, upper_green)
        
        # Cari Lubang Hijau (Hanya Ambil Lubang Besar > 2000px)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in contours:
            if cv2.contourArea(c) > 2000:
                x, y, w, h = cv2.boundingRect(c)
                boxes.append((x, y, w, h))
                
        # Urutkan Lubang dari Atas ke Bawah
        boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
        
        # Buat Layer Foto
        photo_layer = np.zeros_like(frame)
        for i, (x, y, w, h) in enumerate(boxes):
            if i < len(photos):
                p = photos[i].convert("RGB")
                p = ImageOps.fit(p, (w, h), Image.Resampling.LANCZOS)
                p_cv = cv2.cvtColor(np.array(p), cv2.COLOR_RGB2BGR)
                photo_layer[y:y+h, x:x+w] = p_cv
                
        # POTONG PAS SESUAI BENTUK HIJAU (Presisi Pixel)
        mask_3d = cv2.merge([mask, mask, mask])
        photo_clipped = cv2.bitwise_and(photo_layer, mask_3d)
        frame_no_green = cv2.bitwise_and(frame, cv2.bitwise_not(mask_3d))
        
        # Gabungkan
        final = cv2.add(frame_no_green, photo_clipped)
        final_pil = Image.fromarray(cv2.cvtColor(final, cv2.COLOR_BGR2RGB))
        
        st.image(final_pil, use_container_width=True)
        
        # Tombol Download
        buf = io.BytesIO()
        final_pil.save(buf, format="PNG")
        st.download_button("📥 DOWNLOAD HASIL", buf.getvalue(), "hasil_photobooth.png", "image/png")

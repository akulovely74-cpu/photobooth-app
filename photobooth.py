import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageOps
import io

st.set_page_config(page_title="PHOTOBOOTH FIX", layout="wide")

st.title("📸 PHOTOBOOTH PRO")

frame_file = st.file_uploader("1. Upload Frame Green Screen:", type=['png', 'jpg', 'jpeg'])
photo_files = st.file_uploader("2. Upload Foto-foto Kamu:", type=['png', 'jpg', 'jpeg'], accept_multiple_files=True)

if frame_file and photo_files:
    if st.button("PROSES SEKARANG"):
        # 1. Baca Frame
        frame_bytes = np.asarray(bytearray(frame_file.read()), dtype=np.uint8)
        frame = cv2.imdecode(frame_bytes, cv2.IMREAD_COLOR)
        h, w, _ = frame.shape
        
        # 2. Bikin Mask Hijau
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_green = np.array([35, 40, 40])
        upper_green = np.array([85, 255, 255])
        mask = cv2.inRange(hsv, lower_green, upper_green)
        
        # 3. Cari Lubang untuk Lokasi Foto
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 1000]
        boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
        
        # 4. Buat Layer Foto di Bawah
        canvas_photo = np.zeros((h, w, 3), dtype=np.uint8)
        
        for i, (bx, by, bw, bh) in enumerate(boxes):
            if i < len(photo_files):
                img = Image.open(photo_files[i]).convert("RGB")
                img = ImageOps.fit(img, (bw, bh), Image.Resampling.LANCZOS)
                img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                canvas_photo[by:by+bh, bx:bx+bw] = img_cv
        
        # 5. TEMPEL PRESISI (Semua warna hijau diganti foto)
        inv_mask = cv2.bitwise_not(mask)
        frame_decor = cv2.bitwise_and(frame, frame, mask=inv_mask) # Hiasan frame saja
        photo_part = cv2.bitwise_and(canvas_photo, canvas_photo, mask=mask) # Foto saja
        
        final = cv2.add(frame_decor, photo_part)
        
        # Tampilkan Hasil
        final_pil = Image.fromarray(cv2.cvtColor(final, cv2.COLOR_BGR2RGB))
        st.image(final_pil, use_container_width=True)
        
        # Download
        buf = io.BytesIO()
        final_pil.save(buf, format="PNG")
        st.download_button("📥 DOWNLOAD HASIL", buf.getvalue(), "photobooth_berhasil.png", "image/png")

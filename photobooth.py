import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageOps
import io

st.set_page_config(page_title="PHOTOBOOTH", layout="wide")

def detect_and_fill(frame_cv, photos):
    # 1. Ubah ke HSV untuk deteksi warna hijau
    hsv = cv2.cvtColor(frame_cv, cv2.COLOR_BGR2HSV)
    
    # Range warna hijau (sesuaikan dengan warna hijau di frame kamu)
    lower_green = np.array([40, 40, 40])
    upper_green = np.array([80, 255, 255])
    
    mask = cv2.inRange(hsv, lower_green, upper_green)
    
    # 2. Cari kontur (kotak hijau)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 3. Ambil 4 area hijau terbesar saja (abaikan elemen hijau kecil lainnya)
    # Kita filter berdasarkan luas area agar tidak salah deteksi
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w > 100 and h > 100: # Cuma ambil kotak yang cukup besar
            boxes.append((x, y, w, h))
    
    # Sortir dari yang terbesar
    boxes = sorted(boxes, key=lambda b: b[2]*b[3], reverse=True)[:4]
    
    # Sortir lagi berdasarkan posisi (Kiri ke Kanan, Atas ke Bawah)
    boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
    
    # 4. Tempel Foto
    result = frame_cv.copy()
    for i, (x, y, w, h) in enumerate(boxes):
        if i < len(photos):
            p = photos[i].convert("RGB")
            p = ImageOps.fit(p, (w, h), Image.Resampling.LANCZOS)
            p_cv = cv2.cvtColor(np.array(p), cv2.COLOR_RGB2BGR)
            result[y:y+h, x:x+w] = p_cv
            
    return result

# --- UI ---
st.title("📸 PhotoBooth Otomatis")
frame_file = st.file_uploader("Upload File Frame (PNG/JPG):", type=['png', 'jpg'])
photo_files = st.file_uploader("Upload 4 Foto:", accept_multiple_files=True)

if frame_file and photo_files and len(photo_files) == 4:
    if st.button("Proses Foto"):
        # Load frame
        file_bytes = np.asarray(bytearray(frame_file.read()), dtype=np.uint8)
        frame_cv = cv2.imdecode(file_bytes, 1)
        
        # Proses
        photos = [Image.open(f) for f in photo_files]
        result_cv = detect_and_fill(frame_cv, photos)
        
        # Tampilkan
        result_img = Image.fromarray(cv2.cvtColor(result_cv, cv2.COLOR_BGR2RGB))
        st.image(result_img, use_container_width=True)

import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageOps
import os
import io

st.set_page_config(page_title="PHOTOBOOTH", layout="wide")

# CSS: Pastikan warning/pesan error terlihat jelas
st.markdown("""
<style>
    .stApp { background-color: #FFFFFF !important; }
    div[data-testid="stWarningContainer"] { background-color: #FFD700 !important; color: black !important; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

st.title("📸 PHOTOBOOTH")

if 'selected_frame' not in st.session_state: st.session_state.selected_frame = ""
if 'photos' not in st.session_state: st.session_state.photos = []

step = st.radio("PILIH TAHAPAN:", ["1. PILIH FRAME", "2. UPLOAD 4 FOTO", "3. HASIL"], horizontal=True)

# TAHAP 1
if step == "1. PILIH FRAME":
    st.subheader("1. Pilih Frame")
    frame_files = [f for f in os.listdir('.') if f.lower().startswith("frame") and f.lower().endswith(('.png', '.jpg'))]
    if not frame_files: st.write("Belum ada file frame di folder (nama file harus diawali 'frame')")
    for f in frame_files:
        if st.button(f"Pilih {f}"):
            st.session_state.selected_frame = f
            st.success(f"Frame {f} terpilih!")

# TAHAP 2
elif step == "2. UPLOAD 4 FOTO":
    if not st.session_state.selected_frame:
        st.warning("⚠️ KAMU HARUS PILIH FRAME DULU DI TAHAP 1!")
    else:
        st.subheader("2. Upload 4 Foto")
        files = st.file_uploader("Upload 4 Foto:", accept_multiple_files=True, type=['jpg','png'])
        if len(files) == 4:
            if st.button("SIMPAN FOTO"):
                st.session_state.photos = [Image.open(f) for f in files]
                st.success("Foto tersimpan!")
        else:
            st.info("Silakan upload tepat 4 foto.")

# TAHAP 3
elif step == "3. HASIL":
    if not st.session_state.selected_frame or len(st.session_state.photos) < 4:
        st.warning("⚠️ LENGKAPI TAHAP 1 DAN 2 DULU!")
    else:
        st.subheader("3. Hasil")
        if st.button("PROSES GAMBAR"):
            frame = cv2.imread(st.session_state.selected_frame)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            boxes = sorted([cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 1000], key=lambda b: (b[1], b[0]))
            
            res = frame.copy()
            for i, (x, y, w, h) in enumerate(boxes[:4]):
                p = ImageOps.fit(st.session_state.photos[i], (w, h))
                p_cv = cv2.cvtColor(np.array(p), cv2.COLOR_RGB2BGR)
                res[y:y+h, x:x+w] = p_cv
            
            st.image(cv2.cvtColor(res, cv2.COLOR_BGR2RGB), use_container_width=True)

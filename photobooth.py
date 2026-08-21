import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageOps
import os

# --- SETTING APLIKASI ---
st.set_page_config(page_title="PHOTOBOOTH", layout="wide")

# CSS Diperbaiki agar teks Radio Button dan Label berwarna hitam pekat
st.markdown("""
<style>
    .stApp { background-color: #FFFFFF; color: #111111; }
    .title-text { text-align: center; font-size: 36px; font-weight: bold; color: #111111; margin-bottom: 20px; }
    
    /* Paksa teks radio button & label jadi hitam */
    div[data-widget="stRadio"] label, div[data-widget="stRadio"] p, div[data-widget="stRadio"] span {
        color: #111111 !important;
        font-weight: bold !important;
    }
    
    .stButton>button { background-color: #111111; color: white; border-radius: 8px; font-weight: bold; border: none; width: 100%; }
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='title-text'>📸 PHOTOBOOTH 📸</div>", unsafe_allow_html=True)

if 'selected_frame' not in st.session_state:
    st.session_state.selected_frame = ""
if 'captured_photos' not in st.session_state:
    st.session_state.captured_photos = []

step = st.radio("PILIH TAHAPAN:", ["1. PILIH FRAME", "2. AMBIL FOTO", "3. FILTER & HASIL"], horizontal=True)

def replace_green_screen(frame_path, photos):
    frame_cv = cv2.imread(frame_path)
    if frame_cv is None: return None
    hsv = cv2.cvtColor(frame_cv, cv2.COLOR_BGR2HSV)
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])
    mask = cv2.inRange(hsv, lower_green, upper_green)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bounding_boxes = sorted([cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 1000], key=lambda b: (b[1] // 50, b[0]))
    result = frame_cv.copy()
    for idx, (x, y, w, h) in enumerate(bounding_boxes):
        if idx < len(photos):
            photo_resized = ImageOps.fit(photos[idx], (w, h), Image.Resampling.LANCZOS)
            photo_cv = cv2.cvtColor(np.array(photo_resized), cv2.COLOR_RGB2BGR)
            sub_frame = result[y:y+h, x:x+w]
            sub_mask = mask[y:y+h, x:x+w]
            mask_3d = np.repeat(sub_mask[:, :, np.newaxis], 3, axis=2)
            result[y:y+h, x:x+w] = np.where(mask_3d > 0, photo_cv, sub_frame)
    return Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))

if step == "1. PILIH FRAME":
    st.subheader("🎨 PILIH DESIGN FRAME")
    
    frame_files = []
    for root, dirs, files in os.walk("."):
        if ".git" in root: continue
        for f in files:
            if f.lower().startswith("frame") and f.lower().endswith(('.png', '.jpg', '.jpeg')):
                frame_files.append(os.path.join(root, f))
                
    frame_files = sorted(frame_files)

    if not frame_files:
        st.warning("Belum ada file frame yang berawalan nama 'frame'")
    else:
        cols = st.columns(4)
        for idx, f_path in enumerate(frame_files):
            with cols[idx % 4]:
                st.image(f_path, use_container_width=True)
                if st.button(f"Pilih Frame {idx+1}", key=f"btn_{idx}"):
                    st.session_state.selected_frame = f_path
                    st.success("Frame Terpilih!")

elif step == "2. AMBIL FOTO":
    img = st.camera_input("Kamera")
    if img:
        if st.button("Simpan"):
            st.session_state.captured_photos.append(Image.open(img))
            st.rerun()
    if st.button("Reset"):
        st.session_state.captured_photos = []
        st.rerun()

elif step == "3. FILTER & HASIL":
    if len(st.session_state.captured_photos) > 0 and st.session_state.selected_frame:
        res = replace_green_screen(st.session_state.selected_frame, st.session_state.captured_photos)
        if res: st.image(res)
    else: 
        st.warning("Pilih frame dan ambil foto dulu!")

import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageOps
import os

st.set_page_config(page_title="PHOTOBOOTH", layout="wide")

st.markdown("<h1 style='text-align: center;'>📸 PHOTOBOOTH 📸</h1>", unsafe_allow_html=True)

# Otomatis cari semua file gambar (png, jpg, jpeg) di seluruh subfolder
@st.cache_data
def get_all_image_files():
    valid_extensions = ('.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG')
    image_paths = []
    for root, dirs, files in os.walk("."):
        # Lewati folder tersembunyi/system
        if ".git" in root or ".streamlit" in root:
            continue
        for file in files:
            if file.endswith(valid_extensions):
                image_paths.append(os.path.join(root, file))
    return sorted(image_paths)

all_images = get_all_image_files()

if 'selected_frame' not in st.session_state and all_images:
    st.session_state.selected_frame = all_images[0]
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
    
    if not all_images:
        st.error("⚠️ SAMA SELEKALI TIDAK ADA FILE GAMBAR DI GITHUB KAMU!")
        st.info("Pastikan kamu sudah upload foto frame ke repository GitHub.")
    else:
        # Tampilkan semua gambar yang ditemukan
        cols = st.columns(4)
        for idx, img_path in enumerate(all_images):
            with cols[idx % 4]:
                st.image(img_path, caption=os.path.basename(img_path), use_container_width=True)
                if st.button(f"Pilih Frame {idx+1}", key=f"btn_{idx}"):
                    st.session_state.selected_frame = img_path
                    st.success(f"Frame terpilih: {os.path.basename(img_path)}")

elif step == "2. AMBIL FOTO":
    img = st.camera_input("Kamera")
    if img:
        if st.button("Simpan"):
            st.session_state.captured_photos.append(Image.open(img))
            st.rerun()
    if st.button("Reset Foto"):
        st.session_state.captured_photos = []
        st.rerun()

elif step == "3. FILTER & HASIL":
    if len(st.session_state.captured_photos) > 0 and st.session_state.selected_frame:
        res = replace_green_screen(st.session_state.selected_frame, st.session_state.captured_photos)
        if res: st.image(res)
    else: 
        st.warning("Ambil foto terlebih dahulu!")

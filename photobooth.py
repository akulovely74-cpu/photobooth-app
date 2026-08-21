import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageEnhance
import os
import io

# --- SETTING APLIKASI ---
st.set_page_config(page_title="PHOTOBOOTH", layout="wide")

# CSS: Tombol lebih cantik & teks tetap terlihat jelas
st.markdown("""
<style>
    .stApp { background-color: #FFFFFF !important; color: #000000 !important; }
    .title-text { text-align: center; font-size: 30px; font-weight: bold; color: #333333; margin-bottom: 20px; }
    div[data-testid="stRadio"] *, div[data-testid="stMarkdownContainer"] * { color: #000000 !important; }
    
    /* Tombol warna biru elegan */
    .stButton>button { background-color: #4A90E2 !important; color: white !important; border-radius: 8px; font-weight: bold; border: none; width: 100%; }
    .stDownloadButton>button { background-color: #27AE60 !important; color: white !important; border-radius: 8px; font-weight: bold; border: none; width: 100%; }
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='title-text'>📸 PHOTOBOOTH 📸</div>", unsafe_allow_html=True)

if 'selected_frame' not in st.session_state: st.session_state.selected_frame = ""
if 'captured_photos' not in st.session_state: st.session_state.captured_photos = []

step = st.radio("PILIH TAHAPAN:", ["1. PILIH FRAME", "2. AMBIL 4 FOTO", "3. FILTER & HASIL"], horizontal=True)

def apply_filter(img, filter_type):
    if filter_type == "Vintage":
        img = ImageEnhance.Color(img).enhance(0.8)
        img = ImageEnhance.Contrast(img).enhance(1.1)
        r, g, b = img.split()
        r = r.point(lambda i: i * 1.1)
        b = b.point(lambda i: i * 0.8)
        img = Image.merge('RGB', (r, g, b))
    elif filter_type == "Black & White (Abu-abu)":
        img = ImageOps.grayscale(img).convert("RGB")
        img = ImageEnhance.Contrast(img).enhance(1.2)
    return img

def replace_green_screen(frame_path, photos, filter_type):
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
            photo = apply_filter(photos[idx], filter_type)
            photo_resized = ImageOps.fit(photo, (w, h), Image.Resampling.LANCZOS)
            photo_cv = cv2.cvtColor(np.array(photo_resized), cv2.COLOR_RGB2BGR)
            sub_frame = result[y:y+h, x:x+w]
            sub_mask = mask[y:y+h, x:x+w]
            mask_3d = np.repeat(sub_mask[:, :, np.newaxis], 3, axis=2)
            result[y:y+h, x:x+w] = np.where(mask_3d > 0, photo_cv, sub_frame)
    return Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))

if step == "1. PILIH FRAME":
    st.subheader("🎨 PILIH DESIGN FRAME")
    frame_files = sorted([os.path.join(r, f) for r, _, fs in os.walk(".") if ".git" not in r for f in fs if f.lower().startswith("frame") and f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    if not frame_files: st.warning("Upload foto frame ke folder kamu!")
    else:
        cols = st.columns(2)
        for idx, f_path in enumerate(frame_files):
            with cols[idx % 2]:
                st.image(f_path, use_container_width=True)
                if st.button(f"Pilih Frame {idx+1}", key=f"btn_{idx}"):
                    st.session_state.selected_frame = f_path
                    st.success("Frame Terpilih!")

elif step == "2. AMBIL 4 FOTO":
    st.write("Silakan upload 4 foto sekaligus:")
    uploaded_files = st.file_uploader("Upload 4 Foto (Sesuai urutan frame):", type=['png', 'jpg', 'jpeg'], accept_multiple_files=True)
    
    if uploaded_files:
        if len(uploaded_files) > 4: st.error("Maksimal 4 foto ya!")
        elif st.button("Simpan 4 Foto Tersebut"):
            st.session_state.captured_photos = [Image.open(f) for f in uploaded_files]
            st.success(f"Berhasil simpan {len(uploaded_files)} foto!")
            
    if st.session_state.captured_photos:
        st.write(f"📸 **Foto tersimpan:** {len(st.session_state.captured_photos)} foto")
        if st.button("Reset Foto"):
            st.session_state.captured_photos = []
            st.rerun()

elif step == "3. FILTER & HASIL":
    if len(st.session_state.captured_photos) >= 1 and st.session_state.selected_frame:
        st.subheader("✨ PILIH FILTER")
        selected_filter = st.selectbox("Filter:", ["Normal", "Vintage", "Black & White (Abu-abu)"])
        final_image = replace_green_screen(st.session_state.selected_frame, st.session_state.captured_photos, selected_filter)
        if final_image:
            st.image(final_image, use_container_width=True)
            buf = io.BytesIO()
            final_image.save(buf, format="PNG")
            st.download_button("📥 DOWNLOAD HD", data=buf.getvalue(), file_name="hasil_photobooth.png", mime="image/png")
    else: st.warning("Pilih frame di Tahap 1 dan Upload 4 foto di Tahap 2!")

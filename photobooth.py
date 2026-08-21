import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageEnhance
import os
import io

# --- SETTING APLIKASI ---
st.set_page_config(page_title="PHOTOBOOTH", layout="wide")

st.markdown("""
<style>
    .stApp, [data-testid="stAppViewContainer"] { background-color: #FFFFFF !important; color: #000000 !important; }
    .title-text { text-align: center; font-size: 36px; font-weight: bold; color: #000000 !important; margin-bottom: 20px; }
    div[data-testid="stRadio"] * { color: #000000 !important; font-weight: bold !important; }
    div[data-testid="stMarkdownContainer"] p { color: #000000 !important; }
    .stButton>button, .stDownloadButton>button { background-color: #000000 !important; color: #FFFFFF !important; border-radius: 8px; font-weight: bold; border: none; width: 100%; }
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='title-text'>📸 PHOTOBOOTH 📸</div>", unsafe_allow_html=True)

if 'selected_frame' not in st.session_state: st.session_state.selected_frame = ""
if 'captured_photos' not in st.session_state: st.session_state.captured_photos = []

step = st.radio("PILIH TAHAPAN:", ["1. PILIH FRAME", "2. AMBIL FOTO", "3. FILTER & HASIL"], horizontal=True)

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
    elif filter_type == "Warm":
        r, g, b = img.split()
        r = r.point(lambda i: i * 1.15)
        img = Image.merge('RGB', (r, g, b))
    elif filter_type == "Cool":
        r, g, b = img.split()
        b = b.point(lambda i: i * 1.2)
        img = Image.merge('RGB', (r, g, b))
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
    if not frame_files: st.warning("Tidak ada file frame.")
    else:
        cols = st.columns(4)
        for idx, f_path in enumerate(frame_files):
            with cols[idx % 4]:
                st.image(f_path, use_container_width=True)
                if st.button(f"Pilih Frame {idx+1}", key=f"btn_{idx}"):
                    st.session_state.selected_frame = f_path
                    st.success("Frame Terpilih!")

elif step == "2. AMBIL FOTO":
    source = st.radio("Pilih sumber foto:", ["📷 Kamera Langsung", "🖼️ Upload dari Galeri"], horizontal=True)
    photo_input = None
    
    if source == "📷 Kamera Langsung":
        photo_input = st.camera_input("Ambil Foto")
    else:
        photo_input = st.file_uploader("Pilih foto dari Galeri:", type=['png', 'jpg', 'jpeg'])

    if photo_input:
        if st.button("Simpan Foto"):
            st.session_state.captured_photos.append(Image.open(photo_input))
            st.success("Foto berhasil disimpan!")
            st.rerun()
            
    if st.session_state.captured_photos:
        st.write(f"📸 **Foto tersimpan:** {len(st.session_state.captured_photos)} foto")
        if st.button("Reset Foto"):
            st.session_state.captured_photos = []
            st.rerun()

elif step == "3. FILTER & HASIL":
    if len(st.session_state.captured_photos) > 0 and st.session_state.selected_frame:
        st.subheader("✨ PILIH FILTER WARNA")
        selected_filter = st.selectbox("Pilih Filter:", ["Normal", "Vintage", "Black & White (Abu-abu)", "Warm", "Cool"])
        final_image = replace_green_screen(st.session_state.selected_frame, st.session_state.captured_photos, selected_filter)
        if final_image:
            st.image(final_image, use_container_width=True)
            buf = io.BytesIO()
            final_image.save(buf, format="PNG")
            st.download_button("📥 DOWNLOAD HASIL FOTO (HD)", data=buf.getvalue(), file_name="photobooth_hasil.png", mime="image/png")
    else: st.warning("Pilih frame dan ambil foto dulu!")

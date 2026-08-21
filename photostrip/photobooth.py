import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageEnhance
import os
from datetime import datetime

# --- SETTING APLIKASI (LATAR PUTIH POLOS) ---
st.set_page_config(page_title="PHOTOBOOTH", layout="wide")

st.markdown("""
<style>
    .stApp { background-color: #FFFFFF; color: #111111; }
    .title-text { text-align: center; font-size: 36px; font-weight: bold; color: #111111; margin-bottom: 20px; }
    .stButton>button { background-color: #111111; color: white; border-radius: 8px; font-weight: bold; border: none; width: 100%; }
    .stButton>button:hover { background-color: #444444; color: white; }
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='title-text'>📸 PHOTOBOOTH 📸</div>", unsafe_allow_html=True)

if 'selected_frame' not in st.session_state:
    st.session_state.selected_frame = "frame1.jpeg"
if 'captured_photos' not in st.session_state:
    st.session_state.captured_photos = []

step = st.radio("PILIH TAHAPAN:", ["1. PILIH FRAME", "2. AMBIL FOTO", "3. FILTER & HASIL"], horizontal=True)

# ---------------------------------------------------------
# FUNGSI MASKING PRESISI
# ---------------------------------------------------------
def replace_green_screen(frame_path, photos):
    frame_cv = cv2.imread(frame_path)
    if frame_cv is None:
        return None

    hsv = cv2.cvtColor(frame_cv, cv2.COLOR_BGR2HSV)
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])

    mask = cv2.inRange(hsv, lower_green, upper_green)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    bounding_boxes = []
    for c in contours:
        if cv2.contourArea(c) > 1000:
            x, y, w, h = cv2.boundingRect(c)
            bounding_boxes.append((x, y, w, h))
    
    bounding_boxes = sorted(bounding_boxes, key=lambda b: (b[1] // 50, b[0]))
    result = frame_cv.copy()

    for idx, (x, y, w, h) in enumerate(bounding_boxes):
        if idx < len(photos):
            photo_pil = photos[idx]
            photo_resized = ImageOps.fit(photo_pil, (w, h), Image.Resampling.LANCZOS)
            photo_cv = cv2.cvtColor(np.array(photo_resized), cv2.COLOR_RGB2BGR)

            sub_frame = result[y:y+h, x:x+w]
            sub_mask = mask[y:y+h, x:x+w]
            mask_3d = np.repeat(sub_mask[:, :, np.newaxis], 3, axis=2)
            sub_result = np.where(mask_3d > 0, photo_cv, sub_frame)

            result[y:y+h, x:x+w] = sub_result

    return Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))


# ==========================================
# STEP 1: PILIH FRAME (20 FRAME)
# ==========================================
if step == "1. PILIH FRAME":
    st.subheader("🎨 PILIH DESIGN FRAME")
    
    TOTAL_FRAMES = 20
    COLS_PER_ROW = 4
    
    # Loop untuk membuat tampilan 20 frame (4 kolom per baris)
    for row_start in range(1, TOTAL_FRAMES + 1, COLS_PER_ROW):
        cols = st.columns(COLS_PER_ROW)
        for i in range(COLS_PER_ROW):
            frame_idx = row_start + i
            if frame_idx <= TOTAL_FRAMES:
                f_name = f"frame{frame_idx}.jpeg"
                f_label = f"Frame {frame_idx}"
                
                with cols[i]:
                    if os.path.exists(f_name):
                        st.image(f_name, caption=f_label, use_container_width=True)
                        if st.button(f"Pilih {f_label}", key=f"btn_{frame_idx}"):
                            st.session_state.selected_frame = f_name
                            st.success(f"{f_label} Terpilih!")
                    else:
                        st.warning(f"File '{f_name}' belum ada")
        st.write("---")

# ==========================================
# STEP 2: AMBIL FOTO
# ==========================================
elif step == "2. AMBIL FOTO":
    st.subheader("📸 AMBIL FOTO KAMERA")
    
    img_file_buffer = st.camera_input("Kamera Photobooth")

    if img_file_buffer is not None:
        if st.button("💾 SIMPAN FOTO INI"):
            bytes_data = img_file_buffer.getvalue()
            cv_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
            cv_img_rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(cv_img_rgb)
            
            st.session_state.captured_photos.append(pil_img)
            st.success(f"Foto ke-{len(st.session_state.captured_photos)} berhasil tersimpan!")

    st.write(f"**Total Foto Terkumpul:** {len(st.session_state.captured_photos)}")
    
    if len(st.session_state.captured_photos) > 0:
        cols = st.columns(len(st.session_state.captured_photos))
        for idx, img in enumerate(st.session_state.captured_photos):
            cols[idx].image(img, caption=f"Foto {idx+1}", use_container_width=True)

    if st.button("Reset Semua Foto"):
        st.session_state.captured_photos = []
        st.rerun()

# ==========================================
# STEP 3: HASIL & DOWNLOAD
# ==========================================
elif step == "3. FILTER & HASIL":
    st.subheader("✨ HASIL PHOTOBOOTH KAMU")
    
    if len(st.session_state.captured_photos) == 0:
        st.warning("⚠️ Kamu belum mengambil foto di Step 2!")
    else:
        filter_type = st.selectbox("Pilih Filter Warna:", ["Original", "Vintage", "Black & White", "High Contrast"])

        processed_photos = []
        for img in st.session_state.captured_photos:
            if filter_type == "Vintage":
                enhancer = ImageEnhance.Color(img)
                img = enhancer.enhance(0.6)
            elif filter_type == "Black & White":
                img = ImageOps.grayscale(img).convert("RGB")
            elif filter_type == "High Contrast":
                enhancer = ImageEnhance.Contrast(img)
                img = enhancer.enhance(1.4)
            processed_photos.append(img)

        final_result = replace_green_screen(st.session_state.selected_frame, processed_photos)

        if final_result is not None:
            st.image(final_result, caption="Hasil Photobooth", use_container_width=True)

            os.makedirs("results", exist_ok=True)
            filename = f"photobooth_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            out_path = os.path.join("results", filename)
            final_result.save(out_path)

            with open(out_path, "rb") as file:
                st.download_button(
                    label="💾 DOWNLOAD / SIMPAN HASIL FOTO",
                    data=file,
                    file_name=filename,
                    mime="image/png"
                )
        else:
            st.error("Gagal membaca file gambar frame. Pastikan file frame sudah ada di folder!")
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
    .stApp { background-color: #FFFFFF !important; color: #000000 !important; }
    .title-text { text-align: center; font-size: 32px; font-weight: bold; color: #111111; margin-bottom: 20px; }
    
    div[data-testid="stRadio"] label, div[data-testid="stRadio"] p, div[data-testid="stRadio"] span {
        color: #111111 !important;
        font-weight: bold !important;
    }
    
    .stButton>button { background-color: #4A90E2 !important; color: white !important; border-radius: 8px; font-weight: bold; border: none; width: 100%; }
    .stDownloadButton>button { background-color: #27AE60 !important; color: white !important; border-radius: 8px; font-weight: bold; border: none; width: 100%; }
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='title-text'>📸 PHOTOBOOTH 📸</div>", unsafe_allow_html=True)

if 'selected_frame' not in st.session_state: 
    st.session_state.selected_frame = ""
if 'captured_photos' not in st.session_state: 
    st.session_state.captured_photos = []

step = st.radio("PILIH TAHAPAN:", ["1. PILIH FRAME", "2. AMBIL/UPLOAD FOTO", "3. FILTER & HASIL"], horizontal=True)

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

def replace_green_screen(frame_path, photos, filter_type="Normal"):
    frame_cv = cv2.imread(frame_path)
    if frame_cv is None: 
        return None
        
    # 1. Soften image untuk merapikan tepi masking
    blurred = cv2.GaussianBlur(frame_cv, (5, 5), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    
    # 2. Toleransi rentang warna hijau yang lebih luas
    lower_green = np.array([25, 30, 30])
    upper_green = np.array([90, 255, 255])
    
    mask = cv2.inRange(hsv, lower_green, upper_green)
    
    # 3. Pembersihan noise & pelebaran area mask agar foto menutup rapat
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel)
    
    # 4. Deteksi kontur slot
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = [c for c in contours if cv2.contourArea(c) > 500]
    
    if not valid_contours:
        st.error("⚠️ Gagal mendeteksi area hijau di frame ini!")
        return Image.fromarray(cv2.cvtColor(frame_cv, cv2.COLOR_BGR2RGB))
        
    # Urutkan slot dari Atas ke Bawah, Kiri ke Kanan
    bounding_boxes = sorted([cv2.boundingRect(c) for c in valid_contours], key=lambda b: (b[1], b[0]))
    
    result = frame_cv.copy()
    
    for idx, (x, y, w, h) in enumerate(bounding_boxes):
        if idx < len(photos):
            photo = apply_filter(photos[idx], filter_type)
            
            # Crop & Resize foto sesuai dimensi slot
            photo_resized = ImageOps.fit(photo, (w, h), Image.Resampling.LANCZOS)
            photo_cv = cv2.cvtColor(np.array(photo_resized), cv2.COLOR_RGB2BGR)
            
            sub_frame = result[y:y+h, x:x+w]
            sub_mask = mask[y:y+h, x:x+w]
            
            mask_3d = cv2.merge([sub_mask, sub_mask, sub_mask])
            
            # Tempel foto HANYA di area hijau mask
            result[y:y+h, x:x+w] = np.where(mask_3d > 0, photo_cv, sub_frame)

    return Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))


# --- TAHAP 1: PILIH FRAME ---
if step == "1. PILIH FRAME":
    st.subheader("🎨 PILIH DESIGN FRAME")
    frame_files = sorted([os.path.join(r, f) for r, _, fs in os.walk(".") if ".git" not in r for f in fs if f.lower().startswith("frame") and f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    if not frame_files: 
        st.warning("⚠️ Belum ada file frame! Pastikan nama file frame diawali kata 'frame' di folder proyek.")
    else:
        cols = st.columns(4)
        for idx, f_path in enumerate(frame_files):
            with cols[idx % 4]:
                st.image(f_path, use_container_width=True)
                if st.button(f"Pilih Frame {idx+1}", key=f"btn_{idx}"):
                    st.session_state.selected_frame = f_path
                    st.success(f"✅ Frame {idx+1} Terpilih!")

# --- TAHAP 2: AMBIL / UPLOAD FOTO ---
elif step == "2. AMBIL/UPLOAD FOTO":
    st.subheader("📸 AMBIL ATAU UPLOAD FOTO")
    
    tab_cam, tab_gal = st.tabs(["📷 Kamera Langsung", "📁 Upload dari Galeri"])
    
    with tab_cam:
        cam_photo = st.camera_input("Ambil Foto")
        if cam_photo:
            if st.button("➕ Simpan Foto Kamera"):
                st.session_state.captured_photos.append(Image.open(cam_photo))
                st.success(f"Foto ke-{len(st.session_state.captured_photos)} disimpan!")
                st.rerun()

    with tab_gal:
        uploaded_files = st.file_uploader("Upload Foto Sekaligus:", type=['png', 'jpg', 'jpeg'], accept_multiple_files=True)
        if uploaded_files:
            if st.button("💾 Simpan Semua Foto Galeri"):
                st.session_state.captured_photos = [Image.open(f) for f in uploaded_files]
                st.success(f"✅ Berhasil menyimpan {len(uploaded_files)} foto!")

    if st.session_state.captured_photos:
        st.write("---")
        st.write(f"📸 **Foto Tersimpan:** {len(st.session_state.captured_photos)} foto")
        
        cols_preview = st.columns(min(len(st.session_state.captured_photos), 4))
        for i, photo_preview in enumerate(st.session_state.captured_photos):
            with cols_preview[i % 4]:
                st.image(photo_preview, caption=f"Foto {i+1}", use_container_width=True)
                
        if st.button("🔄 Reset / Hapus Foto"):
            st.session_state.captured_photos = []
            st.rerun()

# --- TAHAP 3: FILTER & HASIL ---
elif step == "3. FILTER & HASIL":
    st.subheader("✨ HASIL PHOTOBOOTH")
    
    if not st.session_state.selected_frame:
        st.warning("⚠️ Kamu BELUM memilih frame di **Tahap 1**!")
    elif len(st.session_state.captured_photos) == 0:
        st.warning("⚠️ Ambil/Upload minimal 1 foto di **Tahap 2** terlebih dahulu!")
    else:
        selected_filter = st.selectbox("Pilih Filter Foto:", ["Normal", "Vintage", "Black & White (Abu-abu)"])
        
        with st.spinner("Sedang memproses dan memasukkan foto ke frame..."):
            final_image = replace_green_screen(st.session_state.selected_frame, st.session_state.captured_photos, selected_filter)
        
        if final_image:
            st.image(final_image, caption="Hasil Akhir Photobooth", use_container_width=True)
            
            buf = io.BytesIO()
            final_image.save(buf, format="PNG")
            
            st.download_button(
                label="📥 DOWNLOAD HASIL (HD)", 
                data=buf.getvalue(), 
                file_name="photobooth_result.png", 
                mime="image/png"
            )
        else:
            st.error("Gagal memproses frame. Pastikan format file frame valid.")

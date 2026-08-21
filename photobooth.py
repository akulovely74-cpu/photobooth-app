import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageEnhance
from streamlit_cropper import st_cropper
import os
import io

# --- SETTING APLIKASI ---
st.set_page_config(page_title="PHOTOBOOTH", layout="wide")

# CSS: Styling tampilan UI
st.markdown("""
<style>
    .stApp { background-color: #FFFFFF !important; color: #000000 !important; }
    .title-text { text-align: center; font-size: 30px; font-weight: bold; color: #333333; margin-bottom: 20px; }
    div[data-testid="stRadio"] *, div[data-testid="stMarkdownContainer"] * { color: #000000 !important; }
    
    /* Tombol warna biru & hijau elegan */
    .stButton>button { background-color: #4A90E2 !important; color: white !important; border-radius: 8px; font-weight: bold; border: none; width: 100%; }
    .stDownloadButton>button { background-color: #27AE60 !important; color: white !important; border-radius: 8px; font-weight: bold; border: none; width: 100%; }
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='title-text'>📸 PHOTOBOOTH 📸</div>", unsafe_allow_html=True)

# Session State Initialization
if 'selected_frame' not in st.session_state: 
    st.session_state.selected_frame = ""
if 'raw_photos' not in st.session_state:
    st.session_state.raw_photos = []
if 'cropped_photos' not in st.session_state: 
    st.session_state.cropped_photos = {}

step = st.radio("PILIH TAHAPAN:", ["1. PILIH FRAME", "2. AMBIL/ATUR POSISI FOTO", "3. FILTER & HASIL"], horizontal=True)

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

def get_slot_boxes(frame_path):
    """Mendeteksi area slot hijau dan mengembalikan daftar bounding box (x, y, w, h) & ratio aspeknya"""
    frame_cv = cv2.imread(frame_path)
    if frame_cv is None: 
        return [], None, None
        
    hsv = cv2.cvtColor(frame_cv, cv2.COLOR_BGR2HSV)
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])
    
    mask = cv2.inRange(hsv, lower_green, upper_green)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = [c for c in contours if cv2.contourArea(c) > 3000]
    bounding_boxes = sorted([cv2.boundingRect(c) for c in valid_contours], key=lambda b: (b[1] // 100, b[0]))
    
    return bounding_boxes, mask, frame_cv

def replace_green_screen_manual(frame_path, cropped_photos_dict, filter_type):
    bounding_boxes, mask, frame_cv = get_slot_boxes(frame_path)
    if frame_cv is None or not bounding_boxes: 
        return None

    result = frame_cv.copy()
    
    for idx, (x, y, w, h) in enumerate(bounding_boxes[:4]):
        if idx in cropped_photos_dict:
            photo = cropped_photos_dict[idx]
            photo = apply_filter(photo, filter_type)
            
            # Ubah ukuran foto hasil crop pengguna secara presisi agar pas ke slot
            photo_resized = photo.resize((w, h), Image.Resampling.LANCZOS)
            photo_cv = cv2.cvtColor(np.array(photo_resized), cv2.COLOR_RGB2BGR)
            
            # Ambil potongan area frame & mask hijau
            sub_frame = result[y:y+h, x:x+w]
            sub_mask = mask[y:y+h, x:x+w]
            mask_3d = cv2.merge([sub_mask, sub_mask, sub_mask])
            
            # Tempelkan hanya pada piksel area hijau agar hiasan/garis bingkai tidak tertimpa
            filled_sub = np.where(mask_3d > 0, photo_cv, sub_frame)
            result[y:y+h, x:x+w] = filled_sub

    return Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))


# --- TAHAP 1: PILIH FRAME ---
if step == "1. PILIH FRAME":
    st.subheader("🎨 PILIH DESIGN FRAME")
    frame_files = sorted([os.path.join(r, f) for r, _, fs in os.walk(".") if ".git" not in r for f in fs if f.lower().startswith("frame") and f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    if not frame_files: 
        st.warning("⚠️ Belum ada file frame! Pastikan nama file frame diawali kata 'frame' (contoh: frame1.png, frame2.jpg) di folder proyek kamu.")
    else:
        cols = st.columns(2)
        for idx, f_path in enumerate(frame_files):
            with cols[idx % 2]:
                st.image(f_path, use_container_width=True)
                if st.button(f"Pilih Frame {idx+1}", key=f"btn_{idx}"):
                    st.session_state.selected_frame = f_path
                    st.session_state.cropped_photos = {} # Reset crop ketika frame diganti
                    st.success(f"✅ Frame {idx+1} Terpilih!")


# --- TAHAP 2: AMBIL / UPLOAD & ATUR POSISI 4 FOTO ---
elif step == "2. AMBIL 4 FOTO":
    st.subheader("📸 UPLOAD & ATUR POSISI FOTO")
    
    if not st.session_state.selected_frame:
        st.warning("⚠️ Pilih frame terlebih dahulu di **Tahap 1** untuk menentukan rasio pemotongan foto secara otomatis!")
    else:
        st.info("Unggah **tepat 4 foto**, lalu atur area/posisi foto menggunakan kotak pemotong di bawah agar sesuai slot frame.")
        
        uploaded_files = st.file_uploader("Upload 4 Foto Sekaligus:", type=['png', 'jpg', 'jpeg'], accept_multiple_files=True)
        
        if uploaded_files:
            if len(uploaded_files) != 4:
                st.error(f"⚠️ Kamu mengupload {len(uploaded_files)} foto. Tolong upload **TEPAT 4 FOTO**!")
            else:
                st.session_state.raw_photos = [Image.open(f) for f in uploaded_files]

        if st.session_state.raw_photos:
            bounding_boxes, _, _ = get_slot_boxes(st.session_state.selected_frame)
            
            st.write("---")
            st.markdown("### ✂️ Atur Posisi Foto Sesuai Slot:")
            
            # Membuat tab untuk mengatur crop masing-masing foto secara interaktif
            tabs = st.tabs([f"Foto {i+1}" for i in range(4)])
            
            for idx, tab in enumerate(tabs):
                with tab:
                    col_crop, col_preview = st.columns([2, 1])
                    
                    # Tentukan rasio aspek otomatis dari slot frame yang terdeteksi
                    aspect_ratio = None
                    if idx < len(bounding_boxes):
                        _, _, w_box, h_box = bounding_boxes[idx]
                        aspect_ratio = (w_box, h_box)
                    
                    with col_crop:
                        st.write("Geser/ubah ukuran kotak pemotong di bawah:")
                        cropped_img = st_cropper(
                            st.session_state.raw_photos[idx],
                            realtime_update=True,
                            box_color='#4A90E2',
                            aspect_ratio=aspect_ratio,
                            key=f"cropper_{idx}"
                        )
                        st.session_state.cropped_photos[idx] = cropped_img
                        
                    with col_preview:
                        st.write("Preview Potongan Foto:")
                        st.image(cropped_img, use_container_width=True)

            st.write("---")
            if len(st.session_state.cropped_photos) == 4:
                st.success("✅ Semua posisi foto berhasil diatur! Silakan lanjut ke Tahap 3.")
            
            if st.button("🔄 Reset Foto"):
                st.session_state.raw_photos = []
                st.session_state.cropped_photos = {}
                st.rerun()


# --- TAHAP 3: FILTER & HASIL ---
elif step == "3. FILTER & HASIL":
    st.subheader("✨ HASIL PHOTOBOOTH")
    
    # Validasi kelengkapan data
    if not st.session_state.selected_frame:
        st.warning("⚠️ Kamu BELUM memilih frame di **Tahap 1**!")
    elif len(st.session_state.cropped_photos) < 4:
        st.warning("⚠️ Foto belum lengkap atau posisi belum diatur di **Tahap 2**!")
    else:
        selected_filter = st.selectbox("Pilih Filter Foto:", ["Normal", "Vintage", "Black & White (Abu-abu)"])
        
        with st.spinner("Memproses dan memasukkan foto ke frame..."):
            final_image = replace_green_screen_manual(
                st.session_state.selected_frame, 
                st.session_state.cropped_photos, 
                selected_filter
            )
        
        if final_image:
            st.image(final_image, caption="Hasil Akhir Photobooth", use_container_width=True)
            
            # Preparation Download
            buf = io.BytesIO()
            final_image.save(buf, format="PNG")
            
            st.download_button(
                label="📥 DOWNLOAD HASIL (HD)", 
                data=buf.getvalue(), 
                file_name="photobooth_result.png", 
                mime="image/png"
            )
        else:
            st.error("Gagal memproses frame. Pastikan format file frame valid dan memiliki area hijau.")

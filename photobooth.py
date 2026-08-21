import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageEnhance
import os
import io

# --- SETTING APLIKASI ---
st.set_page_config(page_title="PHOTOBOOTH", layout="wide")

# CSS Styling Tampilan
st.markdown("""
<style>
    .stApp { background-color: #FFFFFF !important; color: #000000 !important; }
    .title-text { text-align: center; font-size: 30px; font-weight: bold; color: #333333; margin-bottom: 20px; }
    div[data-testid="stRadio"] *, div[data-testid="stMarkdownContainer"] * { color: #000000 !important; }
    
    .stButton>button { background-color: #4A90E2 !important; color: white !important; border-radius: 8px; font-weight: bold; border: none; width: 100%; }
    .stDownloadButton>button { background-color: #27AE60 !important; color: white !important; border-radius: 8px; font-weight: bold; border: none; width: 100%; }
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='title-text'>📸 PHOTOBOOTH 📸</div>", unsafe_allow_html=True)

if 'selected_frame' not in st.session_state: st.session_state.selected_frame = ""
if 'captured_photos' not in st.session_state: st.session_state.captured_photos = []

step = st.radio("PILIH TAHAPAN:", ["1. PILIH FRAME", "2. AMBIL / UPLOAD FOTO", "3. FILTER & HASIL"], horizontal=True)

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

def replace_green_screen_precise(frame_path, photos, filter_type):
    frame_cv = cv2.imread(frame_path)
    if frame_cv is None: return None
    
    hsv = cv2.cvtColor(frame_cv, cv2.COLOR_BGR2HSV)
    
    # Range warna hijau presisi
    lower_green = np.array([35, 50, 50])
    upper_green = np.array([85, 255, 255])
    
    mask = cv2.inRange(hsv, lower_green, upper_green)
    
    # Cari kontur
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Ambil 4 kotak hijau terbesar
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w > 80 and h > 80: # Memastikan hanya mengambil kotak frame
            boxes.append((x, y, w, h))
            
    # Urutkan posisi kotak: Kiri-Atas, Kanan-Atas, Kiri-Bawah, Kanan-Bawah
    boxes = sorted(boxes, key=lambda b: (b[1] // 100, b[0]))
    
    result = frame_cv.copy()
    
    for idx, (x, y, w, h) in enumerate(boxes):
        if idx < len(photos):
            photo = apply_filter(photos[idx], filter_type)
            photo_resized = ImageOps.fit(photo, (w, h), Image.Resampling.LANCZOS)
            photo_cv = cv2.cvtColor(np.array(photo_resized), cv2.COLOR_RGB2BGR)
            
            # Masking rapi khusus di dalam kotak hijau saja
            sub_mask = mask[y:y+h, x:x+w]
            sub_frame = result[y:y+h, x:x+w]
            
            mask_3d = np.repeat(sub_mask[:, :, np.newaxis], 3, axis=2)
            result[y:y+h, x:x+w] = np.where(mask_3d > 0, photo_cv, sub_frame)
            
    return Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))

# --- FITUR TAHAPAN ---
if step == "1. PILIH FRAME":
    st.subheader("🎨 PILIH DESIGN FRAME")
    frame_files = sorted([os.path.join(r, f) for r, _, fs in os.walk(".") if ".git" not in r for f in fs if f.lower().startswith("frame") and f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    if not frame_files:
        st.warning("Tidak ada file frame. Upload file gambar diawali nama 'frame' ke repositori GitHub kamu!")
    else:
        cols = st.columns(2)
        for idx, f_path in enumerate(frame_files):
            with cols[idx % 2]:
                st.image(f_path, use_container_width=True)
                if st.button(f"Pilih Frame {idx+1}", key=f"btn_{idx}"):
                    st.session_state.selected_frame = f_path
                    st.success(f"Frame {idx+1} Terpilih!")

elif step == "2. AMBIL / UPLOAD FOTO":
    source = st.radio("Pilih Sumber Foto:", ["🖼️ Upload 4 Foto dari Galeri", "📷 Ambil Foto lewat Kamera"], horizontal=True)
    
    if source == "🖼️ Upload 4 Foto dari Galeri":
        uploaded_files = st.file_uploader("Upload sekaligus 4 foto:", type=['png', 'jpg', 'jpeg'], accept_multiple_files=True)
        if uploaded_files:
            if st.button("Simpan Foto Galeri"):
                st.session_state.captured_photos = [Image.open(f) for f in uploaded_files[:4]]
                st.success(f"Berhasil menyimpan {len(st.session_state.captured_photos)} foto!")
                st.rerun()
    else:
        cam_photo = st.camera_input("Ambil foto satu per satu (maksimal 4)")
        if cam_photo:
            if st.button("Tambah Foto Ini"):
                if len(st.session_state.captured_photos) < 4:
                    st.session_state.captured_photos.append(Image.open(cam_photo))
                    st.success(f"Foto ke-{len(st.session_state.captured_photos)} tersimpan!")
                    st.rerun()
                else:
                    st.warning("Foto sudah lengkap 4!")

    st.write("---")
    st.write(f"📸 **Jumlah foto tersimpan:** {len(st.session_state.captured_photos)} / 4 foto")
    if st.button("Reset / Hapus Foto"):
        st.session_state.captured_photos = []
        st.rerun()

elif step == "3. FILTER & HASIL":
    if len(st.session_state.captured_photos) > 0 and st.session_state.selected_frame:
        st.subheader("✨ PILIH FILTER & DOWNLOAD")
        selected_filter = st.selectbox("Filter Warna:", ["Normal", "Vintage", "Black & White (Abu-abu)"])
        
        final_image = replace_green_screen_precise(st.session_state.selected_frame, st.session_state.captured_photos, selected_filter)
        
        if final_image:
            st.image(final_image, use_container_width=True)
            buf = io.BytesIO()
            final_image.save(buf, format="PNG")
            st.download_button("📥 DOWNLOAD HD", data=buf.getvalue(), file_name="hasil_photobooth.png", mime="image/png")
    else:
        st.warning("Harap pilih frame di Tahap 1 dan isi foto di Tahap 2 terlebih dahulu!")

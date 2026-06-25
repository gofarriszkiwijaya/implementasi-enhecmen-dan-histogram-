import streamlit as st
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

st.set_page_config(page_title="Image Enhancement Histogram")

st.title("Implementasi Teknik Image Enhancement dengan Analisis Histogram")

uploaded = st.file_uploader(
    "Upload Gambar",
    type=["jpg","jpeg","png"]
)

if uploaded:

    img = Image.open(uploaded)
    img = np.array(img)

    st.subheader("Gambar Asli")
    st.image(img, use_container_width=True)

    # Slider RGB
    st.subheader("Pengaturan RGB")

    red = st.slider("Red", 0.5, 2.0, 1.0)
    green = st.slider("Green", 0.5, 2.0, 1.0)
    blue = st.slider("Blue", 0.5, 2.0, 1.0)

    rgb = img.astype(np.float32)

    rgb[:,:,0] *= red
    rgb[:,:,1] *= green
    rgb[:,:,2] *= blue

    rgb = np.clip(rgb,0,255).astype(np.uint8)

    # Histogram Equalization
    yuv = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV)

    yuv[:,:,0] = cv2.equalizeHist(yuv[:,:,0])

    result = cv2.cvtColor(
        yuv,
        cv2.COLOR_YUV2RGB
    )

    st.subheader("Hasil Image Enhancement")
    st.image(
        result,
        use_container_width=True
    )

    # Histogram
    st.subheader("Analisis Histogram")

    fig, ax = plt.subplots()

    colors = ("r","g","b")

    for i, c in enumerate(colors):

        hist = cv2.calcHist(
            [result],
            [i],
            None,
            [256],
            [0,256]
        )

        ax.plot(hist, color=c)

    ax.set_title("Histogram RGB")
    ax.set_xlabel("Intensitas")
    ax.set_ylabel("Jumlah Pixel")

    st.pyplot(fig)

    # Statistik
    st.subheader("Nilai Citra")

    st.write(
        "Rata-rata Intensitas:",
        round(np.mean(result),2)
    )

    st.write(
        "Nilai Maksimum:",
        int(np.max(result))
    )

    st.write(
        "Nilai Minimum:",
        int(np.min(result))
    )
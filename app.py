import streamlit as st
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from PIL import Image
import io

# ── Page Config ────────────────────────────────────────
st.set_page_config(page_title="Brand Palette Analyzer", layout="wide")
st.title("Brand Palette Analyzer")
st.write("Upload a brand logo to extract its color palette and get insights.")

# ── Helper Functions ────────────────────────────────────

def rgb_to_hex(rgb):
    return "#{:02x}{:02x}{:02x}".format(int(rgb[0]), int(rgb[1]), int(rgb[2]))

def get_luminance(r, g, b):
    r, g, b = r/255, g/255, b/255
    def correct(c):
        return c/12.92 if c <= 0.03928 else ((c+0.055)/1.055)**2.4
    return 0.2126*correct(r) + 0.7152*correct(g) + 0.0722*correct(b)

def contrast_ratio(rgb1, rgb2):
    L1 = get_luminance(*rgb1)
    L2 = get_luminance(*rgb2)
    lighter, darker = max(L1,L2), min(L1,L2)
    return round((lighter+0.05)/(darker+0.05), 2)

def wcag_rating(ratio):
    if ratio >= 7:    return "AAA - Excellent"
    elif ratio >= 4.5: return "AA - Good"
    elif ratio >= 3:   return "AA Large Text - Acceptable"
    else:              return "Fail - Not Accessible"

def get_emotion(hue):
    if hue <= 15 or hue >= 330: return "Urgency / Passion"
    elif hue <= 45:  return "Warmth / Creativity"
    elif hue <= 70:  return "Optimism / Attention"
    elif hue <= 150: return "Growth / Calm"
    elif hue <= 210: return "Clarity / Technology"
    elif hue <= 270: return "Trust / Professionalism"
    else:            return "Luxury / Mystery"

def extract_colors(img_array, num_colors=5):
    pixels = img_array.reshape(-1, 3).astype(np.float32)
    mask = ~((pixels[:,0]>240) & (pixels[:,1]>240) & (pixels[:,2]>240))
    pixels = pixels[mask]
    if len(pixels) < num_colors:
        return [], []
    kmeans = KMeans(n_clusters=num_colors, random_state=42, n_init=10)
    kmeans.fit(pixels)
    colors = kmeans.cluster_centers_.astype(int)
    labels = kmeans.labels_
    total = len(labels)
    percentages = [round(np.sum(labels==i)/total*100, 2) for i in range(num_colors)]
    pairs = sorted(zip(percentages, colors.tolist()), reverse=True)
    percentages, colors = zip(*pairs)
    return list(colors), list(percentages)

# ── File Upload ─────────────────────────────────────────
uploaded_file = st.file_uploader("Upload a logo (PNG or JPG)", type=["png","jpg","jpeg"])

if uploaded_file:
    # Load image
    image = Image.open(uploaded_file).convert("RGB")
    img_array = np.array(image)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Uploaded Logo")
        st.image(image, width=300)

    colors, percentages = extract_colors(img_array)

    if colors:
        with col2:
            st.subheader("Dominant Colors")
            for color, pct in zip(colors, percentages):
                hex_code = rgb_to_hex(color)
                st.markdown(
                    f'<div style="background:{hex_code};padding:10px;margin:4px;'
                    f'border-radius:6px;color:{"black" if sum(color)>400 else "white"}">'
                    f'{hex_code} — {pct}%</div>',
                    unsafe_allow_html=True
                )

        # ── Accessibility Section ───────────────────────
        st.subheader("Accessibility Scores (vs White Background)")
        white = (255, 255, 255)
        for color, pct in zip(colors, percentages):
            ratio = contrast_ratio(tuple(color), white)
            rating = wcag_rating(ratio)
            hex_code = rgb_to_hex(color)
            st.write(f"**{hex_code}** ({pct}%) → Contrast: {ratio}:1 → {rating}")

        # ── Emotion Mapping ─────────────────────────────
        st.subheader("Color Emotion Mapping")
        for color, pct in zip(colors, percentages):
            pixel = np.uint8([[color]])
            hsv = cv2.cvtColor(pixel, cv2.COLOR_RGB2HSV)[0][0]
            hue = int(hsv[0]) * 2
            emotion = get_emotion(hue)
            hex_code = rgb_to_hex(color)
            st.write(f"**{hex_code}** → Hue: {hue}° → {emotion}")

        # ── Pie Chart ───────────────────────────────────
        st.subheader("Color Distribution")
        fig, ax = plt.subplots(figsize=(5, 5))
        hex_colors = [rgb_to_hex(c) for c in colors]
        ax.pie(percentages, labels=hex_colors, colors=hex_colors, autopct="%1.1f%%", textprops={'fontsize': 6})
        st.pyplot(fig)
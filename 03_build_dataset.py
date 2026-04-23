import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import os

def rgb_to_hex(rgb):
    return "#{:02x}{:02x}{:02x}".format(int(rgb[0]), int(rgb[1]), int(rgb[2]))

def rgb_to_hsv(rgb):
    pixel = np.uint8([[rgb]])
    hsv = cv2.cvtColor(pixel, cv2.COLOR_RGB2HSV)
    return hsv[0][0]  # returns [H, S, V]  — H is 0–180 in OpenCV


def get_color_emotion(hue, saturation, value):
    """
    Map a color to a brand personality emotion.
    All inputs are AFTER converting OpenCV hue × 2, so:
      hue        → 0–360  (standard degrees)
      saturation → 0–255  (OpenCV scale)
      value      → 0–255  (OpenCV scale)

    Priority order:
      1. Greyscale trap  — catch colors with no real hue first
      2. Pastel gate     — washed-out colors behave differently from vivid ones
      3. Dark+muted gate — dark muted tones = sophistication regardless of hue
      4. Hue routing     — only for genuinely chromatic colors
    """

    # ── 1. GREYSCALE / NEAR-NEUTRAL ─────────────────────────────────────────
    # saturation < 25 means no real color — hue value is meaningless/default 0
    if saturation < 25:
        if value < 60:
            return "sophistication/elegance"   # near-black
        elif value > 210:
            return "minimalism/clarity"        # near-white
        else:
            return "neutrality/balance"        # mid-grey

    # ── 2. PASTEL / WASHED-OUT GATE ─────────────────────────────────────────
    # Low-ish saturation + high brightness = pastel (light pink, peach, cream)
    # Without this, light pink (hue≈8) wrongly hits urgency/passion
    if saturation < 80 and value > 180:
        return "warmth/creativity"

    # ── 3. DARK + MUTED GATE ────────────────────────────────────────────────
    # Low saturation + low value = dark muted tone → rich, serious, premium
    if saturation < 100 and value < 120:
        return "sophistication/elegance"

    # ── 4. CHROMATIC — route by hue ─────────────────────────────────────────

    # 🔴 RED / BURGUNDY  (0–15 and 330–360)
    if hue <= 15 or hue >= 330:
        if saturation < 120 and value < 160:
            return "sophistication/elegance"   # dark muted red = burgundy/luxury
        return "urgency/passion"               # bright red = energy

    # 🟠 ORANGE  (16–45)
    elif hue <= 45:
        return "warmth/creativity"

    # 🟡 YELLOW / GOLD  (46–70)
    elif hue <= 70:
        if value < 160:
            return "warmth/creativity"         # muted gold = premium warmth
        return "optimism/attention"            # bright yellow = cheerful

    # 🟢 GREEN  (71–150)
    elif hue <= 150:
        if saturation > 140 and value > 160:
            return "energy"             # vivid green = fresh, energetic
        return "calm"                   # muted/dark green = nature, calm

    # 🩵 CYAN / TEAL  (151–210)
    elif hue <= 210:
        return "clarity"

    # 🔵 BLUE  (211–270)
    elif hue <= 270:
        if value < 130:
            return "sophistication/elegance"   # dark navy = premium, authority
        return "trust"         # medium/bright blue = reliable

    # 🟣 PURPLE / MAGENTA  (271–330)
    elif hue <= 330:
        if saturation > 150 and value > 160:
            return "warmth/creativity"         # bright magenta/fuchsia = bold, playful
        return "sophistication/elegance"       # purple/plum = luxury, mystery

    return "neutrality/balance"                # fallback


def extract_colors(image_path, num_colors=5):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Could not load: {image_path}")
        return []

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pixels  = img_rgb.reshape(-1, 3)
    pixels  = np.float32(pixels)

    # Remove white AND black backgrounds
    mask = ~(
        ((pixels[:, 0] > 240) & (pixels[:, 1] > 240) & (pixels[:, 2] > 240)) |
        ((pixels[:, 0] < 15)  & (pixels[:, 1] < 15)  & (pixels[:, 2] < 15))
    )
    pixels = pixels[mask]

    if len(pixels) < num_colors:
        print(f"Not enough pixels after masking: {image_path}")
        return []

    kmeans = KMeans(n_clusters=num_colors, random_state=42, n_init=10)
    kmeans.fit(pixels)

    colors = kmeans.cluster_centers_.astype(int)
    labels = kmeans.labels_
    total  = len(labels)

    results = []
    for i in range(num_colors):
        count    = np.sum(labels == i)
        pct      = round(count / total * 100, 2)
        rgb      = colors[i]
        hsv      = rgb_to_hsv(rgb)
        hex_code = rgb_to_hex(rgb)

        hue_360 = int(hsv[0]) * 2   # OpenCV 0–180 → standard 0–360
        sat     = int(hsv[1])
        val     = int(hsv[2])

        emotion = get_color_emotion(hue_360, sat, val)

        results.append({
            "hex":        hex_code,
            "r":          int(rgb[0]),
            "g":          int(rgb[1]),
            "b":          int(rgb[2]),
            "hue":        hue_360,
            "saturation": sat,
            "value":      val,
            "percentage": pct,
            "emotion":    emotion
        })

    results.sort(key=lambda x: x["percentage"], reverse=True)
    return results


def process_all_brands():
    rows      = []
    base_path = "data/brands"

    for industry in os.listdir(base_path):
        industry_path = os.path.join(base_path, industry)
        if not os.path.isdir(industry_path):
            continue

        for filename in os.listdir(industry_path):
            if not filename.endswith(".png"):
                continue

            brand_name = filename.replace(".png", "")
            image_path = os.path.join(industry_path, filename).replace("\\", "/")

            print(f"Processing: {brand_name} ({industry})")

            colors = extract_colors(image_path)
            if not colors:
                continue

            for rank, color in enumerate(colors[:3], start=1):
                rows.append({
                    "brand":      brand_name,
                    "industry":   industry,
                    "color_rank": rank,
                    **color
                })

    df = pd.DataFrame(rows)
    df.to_csv("outputs/brand_palette_data.csv", index=False)
    print("\nDataset saved to outputs/brand_palette_data.csv")
    print(df.head(10))
    return df


df = process_all_brands()
print(df.sample(2))
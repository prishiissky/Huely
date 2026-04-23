import pandas as pd

def get_luminance(r, g, b):
    # Normalize to 0-1
    r, g, b = r/255, g/255, b/255

    # Gamma correction
    def correct(c):
        if c <= 0.03928:
            return c / 12.92
        else:
            return ((c + 0.055) / 1.055) ** 2.4

    r, g, b = correct(r), correct(g), correct(b)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b

def contrast_ratio(rgb1, rgb2):
    L1 = get_luminance(*rgb1)
    L2 = get_luminance(*rgb2)
    lighter = max(L1, L2)
    darker = min(L1, L2)
    return round((lighter + 0.05) / (darker + 0.05), 2)

def wcag_rating(ratio):
    if ratio >= 7:
        return "AAA - Excellent"
    elif ratio >= 4.5:
        return "AA - Good"
    elif ratio >= 3:
        return "AA Large - Acceptable"
    else:
        return "Fail - Not Accessible"

# Load your dataset
df = pd.read_csv("outputs/brand_palette_data.csv")

# Test each brand's primary color against white background
print("Accessibility Scores (Primary Color vs White Background)")
print("=" * 60)

white = (255, 255, 255)

for brand in df["brand"].unique():
    brand_df = df[df["brand"] == brand]
    primary = brand_df[brand_df["color_rank"] == 1].iloc[0]
    rgb = (int(primary["r"]), int(primary["g"]), int(primary["b"]))
    ratio = contrast_ratio(rgb, white)
    rating = wcag_rating(ratio)
    print(f"{brand:<15} HEX: {primary['hex']}   Contrast: {ratio}:1   → {rating}")
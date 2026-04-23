import pandas as pd
import numpy as np

df = pd.read_csv("outputs/brand_palette_data.csv")

print("Raw data shape:", df.shape)

brands = []

for brand in df["brand"].unique():
    brand_df = df[df["brand"] == brand]

    industry = brand_df["industry"].iloc[0]

    primary = brand_df[brand_df["color_rank"] == 1]
    if primary.empty:
        continue
    primary = primary.iloc[0]

    avg_hue        = brand_df["hue"].mean()
    avg_saturation = brand_df["saturation"].mean()
    avg_value      = brand_df["value"].mean()

    # Warm: reds/oranges/yellows (0–60) and warm purples/pinks (300–360)
    warm_colors = brand_df[(brand_df["hue"] <= 60) | (brand_df["hue"] >= 300)]
    warm_ratio  = len(warm_colors) / len(brand_df)

    # Cool: greens through blues and indigos (120–240)
    cool_colors = brand_df[(brand_df["hue"] >= 120) & (brand_df["hue"] <= 240)]
    cool_ratio  = len(cool_colors) / len(brand_df)

    # Dark: value below 80 out of 255
    dark_colors = brand_df[brand_df["value"] < 80]
    dark_ratio  = len(dark_colors) / len(brand_df)

    # Muted: saturation below 60 out of 255
    # (lowered from 30 — catches more genuinely desaturated colors)
    muted_colors = brand_df[brand_df["saturation"] < 60]
    muted_ratio  = len(muted_colors) / len(brand_df)

    # Luxury hue ratio: colors in burgundy/wine (0–30) or purple range (270–360)
    luxury_hue_colors = brand_df[
        (brand_df["hue"] <= 30) | (brand_df["hue"] >= 270)
    ]
    luxury_hue_ratio = len(luxury_hue_colors) / len(brand_df)

    primary_hue = int(primary["hue"])
    primary_sat = int(primary["saturation"])
    primary_val = int(primary["value"])

    brands.append({
        "brand":             brand,
        "industry":          industry,
        "avg_hue":           round(avg_hue, 2),
        "avg_saturation":    round(avg_saturation, 2),
        "avg_value":         round(avg_value, 2),
        "warm_ratio":        round(warm_ratio, 2),
        "cool_ratio":        round(cool_ratio, 2),
        "dark_ratio":        round(dark_ratio, 2),
        "muted_ratio":       round(muted_ratio, 2),
        "luxury_hue_ratio":  round(luxury_hue_ratio, 2),
        "primary_hue":       primary_hue,
        "primary_sat":       primary_sat,
        "primary_val":       primary_val,
    })

features_df = pd.DataFrame(brands)


def auto_label(row):
    s   = row["avg_saturation"]   # 0–255
    v   = row["avg_value"]        # 0–255
    m   = row["muted_ratio"]      # 0–1
    d   = row["dark_ratio"]       # 0–1
    h   = row["avg_hue"]          # 0–360
    lhr = row["luxury_hue_ratio"] # 0–1  ← new feature

    # ── MINIMAL ──────────────────────────────────────────────────────────
    # Near-greyscale palette: very low saturation across the board.
    # Covers black logos, white logos, silver/grey brands.
    if s < 30:
        return "minimal"

    # ── LUXURY ───────────────────────────────────────────────────────────
    # Signature: dark tones + muted palette + colours in the burgundy/purple
    # hue family. All three signals must fire together to avoid false positives.
    #
    # Condition A — hue-driven luxury: lots of purples/burgundies AND dark AND muted
    if lhr >= 0.4 and d >= 0.3 and m >= 0.15:
        return "luxury"

    # Condition B — value/saturation-driven luxury: very dark overall palette
    # with moderate desaturation (e.g. dark navy, dark forest brands sometimes
    # read as luxury without being purple)
    if d >= 0.5 and m >= 0.3 and s < 100:
        return "luxury"

    # ── PLAYFUL ──────────────────────────────────────────────────────────
    # High saturation AND high brightness — vivid, energetic, fun.
    # Both gates must be high so we don't accidentally catch neon-dark brands.
    if s > 120 and v > 180:
        return "playful"

    # ── PROFESSIONAL ─────────────────────────────────────────────────────
    # Everything else: structured, balanced, medium tones.
    return "professional"


features_df["label"] = features_df.apply(auto_label, axis=1)



print("\nFeature dataset shape:", features_df.shape)
print("\nAuto label distribution:")
print(features_df["label"].value_counts())
print("\nFull labeled table:")
print(features_df[[
    "brand", "avg_saturation", "avg_value",
    "dark_ratio", "muted_ratio", "luxury_hue_ratio", "label"
]].to_string())

features_df.to_csv("outputs/brand_features.csv", index=False)
print("\nSaved to outputs/brand_features.csv")
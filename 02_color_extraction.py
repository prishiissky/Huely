import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

def extract_dominant_colors(image_path, num_colors=5):
    # Load and convert image
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Reshape image into a list of pixels
    # From (height, width, 3) → (total_pixels, 3)
    pixels = img_rgb.reshape(-1, 3)
    pixels = np.float32(pixels)

    # Remove white and near-white pixels (background)
    mask = ~(
        (pixels[:, 0] > 240) &
        (pixels[:, 1] > 240) &
        (pixels[:, 2] > 240)
    )
    pixels = pixels[mask]

    # K-Means clustering
    # This groups similar colors together
    kmeans = KMeans(n_clusters=num_colors, random_state=42, n_init=10)
    kmeans.fit(pixels)

    # Get the dominant colors (cluster centers)
    colors = kmeans.cluster_centers_.astype(int)

    # Get percentage of each color
    labels = kmeans.labels_
    total = len(labels)
    percentages = []
    for i in range(num_colors):
        count = np.sum(labels == i)
        percentages.append(round(count / total * 100, 2))

    # Sort by percentage (most dominant first)
    sorted_pairs = sorted(zip(percentages, colors.tolist()), reverse=True)
    percentages, colors = zip(*sorted_pairs)

    return list(colors), list(percentages)


def rgb_to_hex(rgb):
    return "#{:02x}{:02x}{:02x}".format(rgb[0], rgb[1], rgb[2])


def show_palette(image_path, num_colors=5):
    colors, percentages = extract_dominant_colors(image_path, num_colors)

    print(f"\nDominant Colors in: {image_path}")
    print("-" * 40)
    for i, (color, pct) in enumerate(zip(colors, percentages)):
        hex_code = rgb_to_hex(color)
        print(f"Color {i+1}: RGB{tuple(color)}  HEX: {hex_code}  →  {pct}%")

    # Draw a color palette bar
    palette = np.zeros((100, 500, 3), dtype=np.uint8)
    x = 0
    for color, pct in zip(colors, percentages):
        width = int(5 * pct)  # scale to 500px total
        palette[:, x:x+width] = color
        x += width

    plt.figure(figsize=(10, 2))
    plt.imshow(palette)
    plt.axis("off")
    plt.title(f"Color Palette - {image_path.split('/')[-1]}")
    plt.tight_layout()

    save_name = image_path.split("/")[-1].replace(".png", "_palette.png")
    plt.savefig(f"outputs/{save_name}")
    plt.show()

    return colors, percentages


# Run it on your images
show_palette("data/brands/beauty/mars.png")
show_palette("data/brands/food/starbucks.png")
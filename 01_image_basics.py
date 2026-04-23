import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the image
img = cv2.imread("data/brands/beauty/mars"
".png")

# Check what it is
print("Type:", type(img))
print("Shape:", img.shape)
print("First pixel (BGR):", img[0][0])

# Convert BGR to RGB
# OpenCV loads images in BGR order by default
# We convert so colors display correctly
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

print("First pixel (RGB):", img_rgb[0][0])

# Display both versions
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].imshow(img)
axes[0].set_title("BGR - Wrong Colors")
axes[0].axis("off")

axes[1].imshow(img_rgb)
axes[1].set_title("RGB - Correct Colors")
axes[1].axis("off")

plt.tight_layout()
plt.savefig("outputs/step1_image_test.png")
plt.show()

print("Done. Check outputs folder.")
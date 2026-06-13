import cv2
import numpy as np
import matplotlib.pyplot as plt

print("="*50)
print("PROBLEM 1: Histogram of 8-bit Grayscale Image")
print("="*50)

# Get image path from user
image_path = input("\nEnter image filename (e.g., photo.jpg): ")

# Read image in grayscale
img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

if img is None:
    print(f"\nERROR: Cannot read '{image_path}'")
    print("Make sure the file exists in the current folder")
    exit()

print(f"\n✓ Image loaded successfully!")
print(f"  Size: {img.shape[1]} x {img.shape[0]} pixels")

# Calculate histogram
hist = cv2.calcHist([img], [0], None, [256], [0, 256])

# Display results
plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
plt.imshow(img, cmap='gray')
plt.title('Original Grayscale Image', fontsize=14, fontweight='bold')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.plot(hist, color='black', linewidth=2)
plt.fill_between(range(256), hist.flatten(), alpha=0.3)
plt.title('Histogram (256 bins)', fontsize=14, fontweight='bold')
plt.xlabel('Pixel Intensity (0 to 255)', fontsize=12)
plt.ylabel('Number of Pixels', fontsize=12)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("\n✓ Histogram displayed successfully!")
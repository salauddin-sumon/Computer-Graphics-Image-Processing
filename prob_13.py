import cv2
import numpy as np
import matplotlib.pyplot as plt

print("="*50)
print("PROBLEM 13: Histogram Equalization")
print("="*50)

# Read image
img = cv2.imread('mypic.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    img = cv2.imread('input.jpg', cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Error: No image found")
    exit()

equalized = cv2.equalizeHist(img)

# Display
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].imshow(img, cmap='gray')
axes[0].set_title('Original Image', fontsize=12)
axes[0].axis('off')

axes[1].imshow(equalized, cmap='gray')
axes[1].set_title('Histogram Equalized', fontsize=12)
axes[1].axis('off')

plt.tight_layout()
plt.show()

print(f"Original mean: {np.mean(img):.2f}, std: {np.std(img):.2f}")
print(f"Equalized mean: {np.mean(equalized):.2f}, std: {np.std(equalized):.2f}")
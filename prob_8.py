import cv2
import numpy as np
import matplotlib.pyplot as plt

print("="*50)
print("PROBLEM 8: Thresholding Operation")
print("="*50)

# Read image
img = cv2.imread('mypic.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    img = cv2.imread('input.jpg', cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Error: No image found")
    exit()

_, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

# Display
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].imshow(img, cmap='gray')
axes[0].set_title('Original Image', fontsize=12)
axes[0].axis('off')

axes[1].imshow(binary, cmap='gray')
axes[1].set_title('Thresholded (127)', fontsize=12)
axes[1].axis('off')

plt.tight_layout()
plt.show()

black = np.sum(binary == 0)
white = np.sum(binary == 255)
print(f"Black pixels: {black}, White pixels: {white}")
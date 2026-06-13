import cv2
import numpy as np
import matplotlib.pyplot as plt

print("="*50)
print("PROBLEM 5: Image Multiplication and Division")
print("="*50)

# Read image
img = cv2.imread('mypic.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    img = cv2.imread('input.jpg', cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Error: No image found")
    exit()

multiplied = np.clip(img * 1.5, 0, 255).astype(np.uint8)
divided = np.clip(img / 2, 0, 255).astype(np.uint8)

# Display
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(img, cmap='gray')
axes[0].set_title('Original Image', fontsize=12)
axes[0].axis('off')

axes[1].imshow(multiplied, cmap='gray')
axes[1].set_title('Multiplied by 1.5', fontsize=12)
axes[1].axis('off')

axes[2].imshow(divided, cmap='gray')
axes[2].set_title('Divided by 2', fontsize=12)
axes[2].axis('off')

plt.tight_layout()
plt.show()

print(f"Original mean: {np.mean(img):.2f}")
print(f"Multiplied mean: {np.mean(multiplied):.2f}")
print(f"Divided mean: {np.mean(divided):.2f}")
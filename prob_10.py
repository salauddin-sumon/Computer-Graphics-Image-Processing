import cv2
import numpy as np
import matplotlib.pyplot as plt

print("="*50)
print("PROBLEM 10: Exponential/Gamma Transformation")
print("="*50)

# Read image
img = cv2.imread('mypic.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    img = cv2.imread('input.jpg', cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Error: No image found")
    exit()

gamma = 0.5
gamma_img = np.uint8(((img / 255) ** gamma) * 255)

# Display
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].imshow(img, cmap='gray')
axes[0].set_title('Original Image', fontsize=12)
axes[0].axis('off')

axes[1].imshow(gamma_img, cmap='gray')
axes[1].set_title(f'Gamma (γ={gamma})', fontsize=12)
axes[1].axis('off')

plt.tight_layout()
plt.show()

print(f"Formula: s = c * r^γ")
print(f"Original mean: {np.mean(img):.2f}")
print(f"Gamma mean: {np.mean(gamma_img):.2f}")
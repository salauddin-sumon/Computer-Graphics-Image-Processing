import cv2
import numpy as np
import matplotlib.pyplot as plt

print("="*50)
print("PROBLEM 12: Contrast Stretch (Percentile Method)")
print("="*50)

# Read image
img = cv2.imread('mypic.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    img = cv2.imread('input.jpg', cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Error: No image found")
    exit()

c = np.percentile(img, 5)
d = np.percentile(img, 95)
stretched = np.clip((img - c) * (255 / (d - c)), 0, 255).astype(np.uint8)

# Display
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].imshow(img, cmap='gray')
axes[0].set_title('Original Image', fontsize=12)
axes[0].axis('off')
axes[0].text(10, 20, f'Min:{np.min(img)} Max:{np.max(img)}', color='white')

axes[1].imshow(stretched, cmap='gray')
axes[1].set_title('Contrast Stretched', fontsize=12)
axes[1].axis('off')
axes[1].text(10, 20, f'Min:{np.min(stretched)} Max:{np.max(stretched)}', color='white')

plt.tight_layout()
plt.show()

print(f"5th percentile (c): {c:.1f}")
print(f"95th percentile (d): {d:.1f}")
print(f"Original range: {np.min(img)}-{np.max(img)}")
print(f"Stretched range: {np.min(stretched)}-{np.max(stretched)}")
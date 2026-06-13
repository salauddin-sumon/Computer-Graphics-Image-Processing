import cv2
import numpy as np
import matplotlib.pyplot as plt

print("="*50)
print("PROBLEM 11: Differentiate Bad vs Good Image")
print("="*50)

# Read image
img = cv2.imread('mypic.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    img = cv2.imread('input.jpg', cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Error: No image found")
    exit()

mean = np.mean(img)
std = np.std(img)

# Display
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].imshow(img, cmap='gray')
axes[0].set_title('Image', fontsize=12)
axes[0].axis('off')

# Display metrics
axes[1].axis('off')
metrics = f"Mean: {mean:.2f}\nStd Dev: {std:.2f}\n\n"
if 80 < mean < 170 and std > 50:
    metrics += "Result: GOOD Image"
    color = 'green'
else:
    metrics += "Result: BAD Image"
    color = 'red'
axes[1].text(0.3, 0.5, metrics, fontsize=16, color=color, fontweight='bold')
axes[1].set_title('Quality Assessment', fontsize=12)

plt.tight_layout()
plt.show()

print(f"Mean: {mean:.2f}, Std: {std:.2f}")
import cv2
import numpy as np
import matplotlib.pyplot as plt

print("="*50)
print("PROBLEM 7: Binary XOR Operation")
print("="*50)

# Read images
img1 = cv2.imread('mypic.jpg', cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread('input.jpg', cv2.IMREAD_GRAYSCALE)

if img1 is None or img2 is None:
    print("Error: Cannot read images")
    exit()

# Resize if needed
if img1.shape != img2.shape:
    img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

# Convert to binary
_, binary1 = cv2.threshold(img1, 127, 255, cv2.THRESH_BINARY)
_, binary2 = cv2.threshold(img2, 127, 255, cv2.THRESH_BINARY)
xor_result = cv2.bitwise_xor(binary1, binary2)

# Display
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(binary1, cmap='gray')
axes[0].set_title('Binary Image 1', fontsize=12)
axes[0].axis('off')

axes[1].imshow(binary2, cmap='gray')
axes[1].set_title('Binary Image 2', fontsize=12)
axes[1].axis('off')

axes[2].imshow(xor_result, cmap='gray')
axes[2].set_title('XOR Result', fontsize=12)
axes[2].axis('off')

plt.tight_layout()
plt.show()

white = np.sum(xor_result == 255)
print(f"XOR white pixels: {white}/{xor_result.size} ({white/xor_result.size*100:.2f}%)")
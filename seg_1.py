import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image
img = cv2.imread('input.jpg', cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Error: Could not read 'input.jpg'")
    exit()

# First-order derivative (Sobel)
sobel_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
sobel_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
first_order = np.sqrt(sobel_x**2 + sobel_y**2)

# Second-order derivative (Laplacian)
laplacian = cv2.Laplacian(img, cv2.CV_64F, ksize=3)
second_order = np.abs(laplacian)

# Zero-crossing detection for Laplacian
zero_crossing = np.zeros_like(laplacian)
for i in range(1, laplacian.shape[0]-1):
    for j in range(1, laplacian.shape[1]-1):
        if laplacian[i,j] > 0:
            if (laplacian[i-1,j] < 0 or laplacian[i+1,j] < 0 or
                laplacian[i,j-1] < 0 or laplacian[i,j+1] < 0):
                zero_crossing[i,j] = 255

# Normalize
first_order = (first_order / first_order.max() * 255).astype(np.uint8)
second_order = np.clip(second_order, 0, 255).astype(np.uint8)

# Display
plt.figure(figsize=(12,8))
plt.subplot(2,2,1), plt.imshow(img, cmap='gray'), plt.title('Original')
plt.subplot(2,2,2), plt.imshow(first_order, cmap='gray'), plt.title('First-order (Sobel)')
plt.subplot(2,2,3), plt.imshow(second_order, cmap='gray'), plt.title('Second-order (Laplacian)')
plt.subplot(2,2,4), plt.imshow(zero_crossing, cmap='gray'), plt.title('Zero-crossings')
plt.tight_layout()
plt.show()

print("Observation:")
print("- First-order: Thick edges, detects gradient magnitude")
print("- Second-order: Thin edges, sensitive to noise")
print("- Zero-crossings: Closed edge contours")
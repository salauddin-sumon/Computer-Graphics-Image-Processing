import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image
img = cv2.imread('input.jpg', cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Error: Could not read 'input.jpg'")
    exit()

# Roberts Cross kernels
roberts_x = np.array([[1, 0], [0, -1]], dtype=np.float32)
roberts_y = np.array([[0, 1], [-1, 0]], dtype=np.float32)

# Apply Roberts
rob_x = cv2.filter2D(img.astype(float), -1, roberts_x)
rob_y = cv2.filter2D(img.astype(float), -1, roberts_y)
roberts = np.sqrt(rob_x**2 + rob_y**2)

# Prewitt kernels
prewitt_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
prewitt_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)

# Apply Prewitt
pre_x = cv2.filter2D(img.astype(float), -1, prewitt_x)
pre_y = cv2.filter2D(img.astype(float), -1, prewitt_y)
prewitt = np.sqrt(pre_x**2 + pre_y**2)

# Sobel
sobel_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
sobel_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
sobel = np.sqrt(sobel_x**2 + sobel_y**2)

# Calculate gradient direction for Sobel
direction = np.arctan2(sobel_y, sobel_x) * 180 / np.pi

# Normalize for display
roberts = (roberts / roberts.max() * 255).astype(np.uint8)
prewitt = (prewitt / prewitt.max() * 255).astype(np.uint8)
sobel = (sobel / sobel.max() * 255).astype(np.uint8)

# Display
plt.figure(figsize=(15,10))
plt.subplot(2,3,1), plt.imshow(img, cmap='gray'), plt.title('Original')
plt.subplot(2,3,2), plt.imshow(roberts, cmap='gray'), plt.title('Roberts')
plt.subplot(2,3,3), plt.imshow(prewitt, cmap='gray'), plt.title('Prewitt')
plt.subplot(2,3,4), plt.imshow(sobel, cmap='gray'), plt.title('Sobel')
plt.subplot(2,3,5), plt.imshow(direction, cmap='hsv'), plt.title('Sobel Edge Direction')
plt.tight_layout()
plt.show()

# Print statistics
print("Edge Detection Comparison:")
print(f"Roberts - Mean: {np.mean(roberts):.2f}, Std: {np.std(roberts):.2f}")
print(f"Prewitt - Mean: {np.mean(prewitt):.2f}, Std: {np.std(prewitt):.2f}")
print(f"Sobel   - Mean: {np.mean(sobel):.2f}, Std: {np.std(sobel):.2f}")
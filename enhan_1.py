import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image
img = cv2.imread('input.jpg', cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Error: Could not read 'input.jpg'")
    exit()

# Add Gaussian noise
gaussian_noise = np.clip(img + np.random.normal(0, 25, img.shape), 0, 255).astype(np.uint8)

# Add Salt & Pepper noise
sp_noise = img.copy()
sp_noise[np.random.random(img.shape) < 0.02] = 255
sp_noise[np.random.random(img.shape) < 0.02] = 0

# Apply 3x3 mean filter
kernel = np.ones((3,3), np.float32)/9
mean_gaussian = cv2.filter2D(gaussian_noise, -1, kernel)
mean_sp = cv2.filter2D(sp_noise, -1, kernel)

# Display results
plt.figure(figsize=(12,8))
plt.subplot(2,3,1), plt.imshow(img, cmap='gray'), plt.title('Original')
plt.subplot(2,3,2), plt.imshow(gaussian_noise, cmap='gray'), plt.title('Gaussian Noise')
plt.subplot(2,3,3), plt.imshow(sp_noise, cmap='gray'), plt.title('Salt & Pepper')
plt.subplot(2,3,5), plt.imshow(mean_gaussian, cmap='gray'), plt.title('Mean Filter on Gaussian')
plt.subplot(2,3,6), plt.imshow(mean_sp, cmap='gray'), plt.title('Mean Filter on S&P')
plt.tight_layout()
plt.show()
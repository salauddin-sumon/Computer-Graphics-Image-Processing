import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import maximum_filter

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

# Apply 5x5 Max filter (order=25)
max_gaussian = maximum_filter(gaussian_noise, size=5)
max_sp = maximum_filter(sp_noise, size=5)

# Display results
plt.figure(figsize=(12,8))
plt.subplot(2,3,1), plt.imshow(img, cmap='gray'), plt.title('Original')
plt.subplot(2,3,2), plt.imshow(gaussian_noise, cmap='gray'), plt.title('Gaussian Noise')
plt.subplot(2,3,3), plt.imshow(sp_noise, cmap='gray'), plt.title('Salt & Pepper')
plt.subplot(2,3,5), plt.imshow(max_gaussian, cmap='gray'), plt.title('Max Filter (5×5) on Gaussian')
plt.subplot(2,3,6), plt.imshow(max_sp, cmap='gray'), plt.title('Max Filter (5×5) on S&P')
plt.tight_layout()
plt.show()
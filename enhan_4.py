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

# Apply Gaussian filter with different sigma
gauss_sigma1 = cv2.GaussianBlur(gaussian_noise, (0,0), 1)
gauss_sigma3 = cv2.GaussianBlur(gaussian_noise, (0,0), 3)
gauss_sigma1_sp = cv2.GaussianBlur(sp_noise, (0,0), 1)
gauss_sigma3_sp = cv2.GaussianBlur(sp_noise, (0,0), 3)

# Display results
plt.figure(figsize=(12,10))
plt.subplot(2,3,1), plt.imshow(img, cmap='gray'), plt.title('Original')
plt.subplot(2,3,2), plt.imshow(gaussian_noise, cmap='gray'), plt.title('Gaussian Noise')
plt.subplot(2,3,3), plt.imshow(sp_noise, cmap='gray'), plt.title('Salt & Pepper')
plt.subplot(2,3,4), plt.imshow(gauss_sigma1, cmap='gray'), plt.title('σ=1 on Gaussian')
plt.subplot(2,3,5), plt.imshow(gauss_sigma3, cmap='gray'), plt.title('σ=3 on Gaussian')
plt.subplot(2,3,6), plt.imshow(gauss_sigma3_sp, cmap='gray'), plt.title('σ=3 on S&P')
plt.tight_layout()
plt.show()

# Observe sharpness change
print("Image Sharpness (higher = sharper):")
print(f"Original: {cv2.Laplacian(img, cv2.CV_64F).var():.2f}")
print(f"σ=1: {cv2.Laplacian(gauss_sigma1, cv2.CV_64F).var():.2f}")
print(f"σ=3: {cv2.Laplacian(gauss_sigma3, cv2.CV_64F).var():.2f}")
print("\nObservation: As σ increases, sharpness decreases (more blurring)")
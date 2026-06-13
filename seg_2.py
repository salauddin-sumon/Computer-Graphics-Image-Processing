import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image
img = cv2.imread('input.jpg', cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Error: Could not read 'input.jpg'")
    exit()

# Add isolated points (for testing)
img_with_points = img.copy()
img_with_points[100:110, 100:110] = 255  # Add white square as points
img_with_points[200:205, 200:205] = 0    # Add black points

# Laplacian mask (standard 3x3)
laplacian_mask = np.array([[1, 1, 1],
                           [1, -8, 1],
                           [1, 1, 1]])

# Apply Laplacian mask
laplacian = cv2.filter2D(img_with_points.astype(float), -1, laplacian_mask)

# Detect isolated points (|R| > threshold)
threshold = np.abs(laplacian).max() * 0.8
points = np.abs(laplacian) > threshold

# Display
plt.figure(figsize=(12,4))
plt.subplot(1,3,1), plt.imshow(img_with_points, cmap='gray'), plt.title('Image with Points')
plt.subplot(1,3,2), plt.imshow(np.abs(laplacian), cmap='gray'), plt.title('Laplacian Response')
plt.subplot(1,3,3), plt.imshow(points, cmap='gray'), plt.title('Detected Points')
plt.tight_layout()
plt.show()

print(f"Detected {np.sum(points)} isolated points")
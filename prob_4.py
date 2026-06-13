import cv2
import numpy as np
import matplotlib.pyplot as plt

img1 = cv2.imread('mypic.jpg', cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread('input.jpg', cv2.IMREAD_GRAYSCALE)

if img1.shape != img2.shape:
    img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

diff = cv2.absdiff(img1, img2)

plt.figure(figsize=(12,4))
plt.subplot(1,3,1), plt.imshow(img1, cmap='gray'), plt.title('Image 1'), plt.axis('off')
plt.subplot(1,3,2), plt.imshow(img2, cmap='gray'), plt.title('Image 2'), plt.axis('off')
plt.subplot(1,3,3), plt.imshow(diff, cmap='gray'), plt.title('Difference'), plt.axis('off')
plt.tight_layout()
plt.show()

print(f"Mean difference: {np.mean(diff):.2f}")
cv2.imwrite('difference.jpg', diff)
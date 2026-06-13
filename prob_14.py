import cv2
import numpy as np
import matplotlib.pyplot as plt

print("="*50)
print("PROBLEM 14: Histogram Matching")
print("="*50)

# Load images
source = cv2.imread('mypic.jpg', cv2.IMREAD_GRAYSCALE)
reference = cv2.imread('input.jpg', cv2.IMREAD_GRAYSCALE)

if source is None or reference is None:
    print("Error: Cannot read images")
    exit()

# Resize if needed
if source.shape != reference.shape:
    reference = cv2.resize(reference, (source.shape[1], source.shape[0]))

# Calculate CDFs
hist_ref, _ = np.histogram(reference, 256, [0,256])
cdf_ref = hist_ref.cumsum() / hist_ref.cumsum()[-1]

hist_src, _ = np.histogram(source, 256, [0,256])
cdf_src = hist_src.cumsum() / hist_src.cumsum()[-1]

# Create mapping
mapping = np.zeros(256, np.uint8)
for i in range(256):
    mapping[i] = np.argmin(np.abs(cdf_ref - cdf_src[i]))

matched = mapping[source]

# Display
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(source, cmap='gray')
axes[0].set_title('Source (mypic.jpg)', fontsize=12)
axes[0].axis('off')

axes[1].imshow(reference, cmap='gray')
axes[1].set_title('Reference (input.jpg)', fontsize=12)
axes[1].axis('off')

axes[2].imshow(matched, cmap='gray')
axes[2].set_title('Histogram Matched', fontsize=12)
axes[2].axis('off')

plt.tight_layout()
plt.show()

print("Histogram matching complete!")
print(f"Source now matches reference histogram")
import cv2
import numpy as np
import matplotlib.pyplot as plt

print("="*50)
print("PROBLEM 2: Histogram with 32 Bins (K=256 intensity levels)")
print("="*50)

# Get image path from user
image_path = input("\nEnter image filename (e.g., photo.jpg): ")

# Read image in grayscale
img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

if img is None:
    print(f"\nERROR: Cannot read '{image_path}'")
    print("Make sure the file exists in the current folder")
    exit()

print(f"\n✓ Image loaded successfully!")
print(f"  Size: {img.shape[1]} x {img.shape[0]} pixels")

# Calculate histogram with 32 bins
hist_32, bin_edges = np.histogram(img, bins=32, range=(0, 256))

# Display results
plt.figure(figsize=(14, 7))

# Bar chart
plt.bar(bin_edges[:-1], hist_32, width=8, align='edge',
        color='steelblue', edgecolor='black', alpha=0.7)

# Add value labels on bars
for i, (start, count) in enumerate(zip(bin_edges[:-1], hist_32)):
    if count > 0:
        plt.text(start + 4, count + max(hist_32)*0.01, str(int(count)),
                fontsize=9, ha='center', rotation=45)

plt.title(f'Histogram with 32 Bins (256 intensity levels compressed to 32 bins)',
          fontsize=14, fontweight='bold')
plt.xlabel('Pixel Intensity Ranges (each bin covers 8 intensity levels)', fontsize=12)
plt.ylabel('Frequency (Number of Pixels)', fontsize=12)
plt.grid(True, alpha=0.3, axis='y')

print("\n✓ Histogram with 32 bins displayed successfully!")
print("\nBin Ranges (each bin covers 8 intensity levels):")
for i, (start, end) in enumerate(zip(bin_edges[:-1], bin_edges[1:])):
    print(f"  Bin {i+1:2d}: {int(start):3d} - {int(end):3d}  →  {int(hist_32[i]):5d} pixels")

plt.tight_layout()
plt.show()
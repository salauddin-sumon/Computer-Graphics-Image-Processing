import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image
img = cv2.imread('input.jpg', cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Error: Could not read 'input.jpg'")
    exit()

# ============ SPATIAL PROPERTIES ============
height, width = img.shape
total_pixels = height * width

# ============ PHYSICAL PROPERTIES ============
# Assuming 96 DPI (standard screen resolution)
dpi = 96
physical_width_inch = width / dpi
physical_height_inch = height / dpi
physical_width_cm = physical_width_inch * 2.54
physical_height_cm = physical_height_inch * 2.54

# Bit depth (8-bit grayscale)
bit_depth = 8
storage_size_bits = total_pixels * bit_depth
storage_size_bytes = storage_size_bits / 8
storage_size_kb = storage_size_bytes / 1024

# ============ INFORMATIONAL PROPERTIES ============
# Calculate histogram
hist, _ = np.histogram(img, bins=256, range=(0, 256))
hist_norm = hist / total_pixels

# Entropy (average information per pixel)
entropy = 0
for p in hist_norm:
    if p > 0:
        entropy -= p * np.log2(p)

# Maximum possible entropy (uniform distribution)
max_entropy = np.log2(256)

# Redundancy
redundancy = max_entropy - entropy

# Dynamic range
dynamic_range = np.max(img) - np.min(img)

# Mean and variance
mean = np.mean(img)
variance = np.var(img)

# ============ DISPLAY RESULTS ============
print("="*60)
print("IMAGE PROPERTIES ANALYSIS")
print("="*60)

print("\n📐 SPATIAL PROPERTIES:")
print(f"  Resolution: {width} x {height} pixels")
print(f"  Total Pixels: {total_pixels:,}")

print("\n📏 PHYSICAL PROPERTIES:")
print(f"  Bit Depth: {bit_depth} bits/pixel")
print(f"  Storage Size: {storage_size_bytes:.0f} bytes ({storage_size_kb:.2f} KB)")
print(f"  Physical Size (96 DPI): {physical_width_inch:.2f}\" x {physical_height_inch:.2f}\"")
print(f"  Physical Size (cm): {physical_width_cm:.2f} cm x {physical_height_cm:.2f} cm")

print("\n📊 INFORMATIONAL PROPERTIES:")
print(f"  Min Intensity: {np.min(img)}")
print(f"  Max Intensity: {np.max(img)}")
print(f"  Dynamic Range: {dynamic_range}")
print(f"  Mean Intensity: {mean:.2f}")
print(f"  Variance: {variance:.2f}")
print(f"  Standard Deviation: {np.std(img):.2f}")
print(f"  Entropy: {entropy:.4f} bits/pixel")
print(f"  Max Possible Entropy: {max_entropy:.4f} bits/pixel")
print(f"  Redundancy: {redundancy:.4f} bits/pixel")
print(f"  Compression Potential: {(1 - entropy/max_entropy)*100:.2f}%")

# Display histogram
plt.figure(figsize=(10,4))
plt.subplot(1,2,1), plt.imshow(img, cmap='gray'), plt.title('Original Image'), plt.axis('off')
plt.subplot(1,2,2), plt.plot(hist, color='black')
plt.title(f'Histogram (Entropy: {entropy:.2f} bits)')
plt.xlabel('Pixel Value'), plt.ylabel('Frequency')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

input("\nPress Enter to exit...")
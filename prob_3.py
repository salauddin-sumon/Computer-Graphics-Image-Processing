import cv2
import numpy as np
import matplotlib.pyplot as plt

print("="*50)
print("PROBLEM 3: Add Constant Value to Each Pixel")
print("="*50)

# Get image path from user
image_path = input("\nEnter image filename (e.g., photo.jpg): ")

# Read image in color (to handle both grayscale and color)
img = cv2.imread(image_path)

if img is None:
    print(f"\nERROR: Cannot read '{image_path}'")
    print("Make sure the file exists in the current folder")
    exit()

# Get constant value
try:
    constant = int(input("Enter constant value to add (0-255, default 50): ") or 50)
    constant = max(0, min(255, constant))  # Clamp between 0-255
except:
    constant = 50

print(f"\n✓ Image loaded successfully!")
print(f"  Size: {img.shape[1]} x {img.shape[0]} pixels")
print(f"  Adding: +{constant} to each pixel")

# Add constant (clip values to 0-255)
result = np.clip(img.astype(int) + constant, 0, 255).astype(np.uint8)

# Display images
plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title('Original Image', fontsize=14, fontweight='bold')
plt.axis('off')

plt.subplot(2, 2, 2)
plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.title(f'Image + {constant}', fontsize=14, fontweight='bold')
plt.axis('off')

plt.subplot(2, 2, 3)
plt.hist(img.ravel(), bins=50, alpha=0.5, label='Original', color='blue')
plt.hist(result.ravel(), bins=50, alpha=0.5, label=f'Added {constant}', color='red')
plt.title('Histogram Comparison', fontsize=12, fontweight='bold')
plt.xlabel('Pixel Intensity')
plt.ylabel('Frequency')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(2, 2, 4)
diff = result.astype(int) - img.astype(int)
plt.imshow(diff[:,:,0], cmap='RdBu', vmin=-255, vmax=255)
plt.colorbar(label='Pixel Difference')
plt.title(f'Difference Map (Added {constant})', fontsize=12, fontweight='bold')
plt.axis('off')

plt.tight_layout()
plt.show()

# Save result
output_name = f"added_{constant}_{image_path}"
cv2.imwrite(output_name, result)
print(f"\n✓ Result saved as: {output_name}")
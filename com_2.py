import cv2
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import heapq

# Read image
img = cv2.imread('input.jpg', cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Error: Could not read 'input.jpg'")
    exit()


# ============ HUFFMAN CODING IMPLEMENTATION ============
class HuffmanNode:
    def __init__(self, value, freq):
        self.value = value
        self.freq = freq
        self.left = None
        self.right = None

    def __lt__(self, other):
        return self.freq < other.freq


def build_huffman_tree(frequencies):
    heap = [HuffmanNode(val, freq) for val, freq in frequencies.items()]
    heapq.heapify(heap)

    while len(heap) > 1:
        left = heapq.heappop(heap)
        right = heapq.heappop(heap)
        merged = HuffmanNode(None, left.freq + right.freq)
        merged.left = left
        merged.right = right
        heapq.heappush(heap, merged)

    return heap[0]


def generate_codes(node, code="", codes={}):
    if node is None:
        return
    if node.value is not None:
        codes[node.value] = code
        return
    generate_codes(node.left, code + "0", codes)
    generate_codes(node.right, code + "1", codes)
    return codes


def encode_image(img, codes):
    flat = img.flatten()
    encoded = ''.join(codes[pixel] for pixel in flat)
    return encoded


def decode_image(encoded_string, tree, shape):
    decoded = []
    node = tree
    for bit in encoded_string:
        if bit == '0':
            node = node.left
        else:
            node = node.right
        if node.value is not None:
            decoded.append(node.value)
            node = tree
    return np.array(decoded, dtype=np.uint8).reshape(shape)


# ============ COMPRESSION PROCESS ============
print("=" * 60)
print("HUFFMAN CODING - IMAGE COMPRESSION")
print("=" * 60)

# Calculate pixel frequencies
pixels = img.flatten()
frequencies = Counter(pixels)
total_pixels = len(pixels)

# Build Huffman tree and codes
print("\n📊 Building Huffman tree...")
tree = build_huffman_tree(frequencies)
codes = generate_codes(tree)

# Calculate statistics
original_bits = total_pixels * 8
encoded_string = encode_image(img, codes)
compressed_bits = len(encoded_string)
compression_ratio = original_bits / compressed_bits
space_saving = (1 - compressed_bits / original_bits) * 100

# Average code length
avg_code_length = sum(len(codes[p]) * freq for p, freq in frequencies.items()) / total_pixels
entropy = -sum((freq / total_pixels) * np.log2(freq / total_pixels) for freq in frequencies.values())

# Decode image
print("🔄 Decoding image...")
decoded_img = decode_image(encoded_string, tree, img.shape)

# Verify perfect reconstruction
is_perfect = np.array_equal(img, decoded_img)

# ============ DISPLAY RESULTS ============
print("\n📊 COMPRESSION RESULTS:")
print(f"  Original size: {original_bits} bits ({original_bits / 8 / 1024:.2f} KB)")
print(f"  Compressed size: {compressed_bits} bits ({compressed_bits / 8 / 1024:.2f} KB)")
print(f"  Compression Ratio: {compression_ratio:.2f}:1")
print(f"  Space Saving: {space_saving:.2f}%")
print(f"  Average Code Length: {avg_code_length:.2f} bits/pixel")
print(f"  Entropy: {entropy:.2f} bits/pixel")
print(f"  Huffman Efficiency: {(entropy / avg_code_length) * 100:.2f}%")

print("\n✅ DECODING VERIFICATION:")
print(f"  Perfect Reconstruction: {'✓ YES' if is_perfect else '✗ NO'}")
print(f"  Original image shape: {img.shape}")
print(f"  Decoded image shape: {decoded_img.shape}")
print(f"  Pixels match: {np.sum(img == decoded_img)}/{total_pixels}")

# Display images
plt.figure(figsize=(12, 4))
plt.subplot(1, 3, 1), plt.imshow(img, cmap='gray'), plt.title('Original Image'), plt.axis('off')
plt.subplot(1, 3, 2), plt.imshow(decoded_img, cmap='gray'), plt.title('Decoded Image'), plt.axis('off')
plt.subplot(1, 3, 3), plt.imshow(cv2.absdiff(img, decoded_img), cmap='gray'), plt.title(
    'Difference (Perfect = Black)'), plt.axis('off')
plt.tight_layout()
plt.show()

input("\nPress Enter to exit...")
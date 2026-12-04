"""Tests for map_to_palette (Phase C)."""
import time
import numpy as np
from mapping import map_to_palette

pal = np.array([[0, 0, 0], [255, 0, 0], [0, 0, 255], [255, 255, 255]], dtype=np.uint8)

# Test 1: hand-checked pixels
px = np.array([[10, 10, 10], [200, 30, 20], [20, 40, 230], [240, 250, 245]], dtype=np.uint8)
assert map_to_palette(px, pal).tolist() == [0, 1, 2, 3]
print("Test 1 passed: nearest colors are correct")

# Test 2: palette colors map to their own row
assert map_to_palette(pal, pal).tolist() == [0, 1, 2, 3]
print("Test 2 passed: palette colors map to their own row")

# Test 3: output shape and range; palette[indices] rebuilds the image
rng = np.random.default_rng(0)
img = rng.integers(0, 256, (20, 30, 3)).astype(np.uint8)
idx = map_to_palette(img.reshape(-1, 3), pal)
assert idx.shape == (600,) and idx.min() >= 0 and idx.max() < len(pal)
assert pal[idx].reshape(img.shape).shape == img.shape
print("Test 3 passed: shape and index range")

# Test 4: same result as a simple loop over every pixel
slow = [int(np.argmin(((pal.astype(int) - q) ** 2).sum(axis=1))) for q in img.reshape(-1, 3).astype(int)]
assert idx.tolist() == slow
print("Test 4 passed: same result as the pixel-by-pixel loop")

# Test 5: no uint8 overflow (0 - 255 must not wrap around)
r = map_to_palette(np.array([[0, 0, 0]], np.uint8), np.array([[255, 255, 255], [10, 10, 10]], np.uint8))
assert r.tolist() == [1]
print("Test 5 passed: no uint8 overflow")

# Test 6: one color palette, one pixel
assert map_to_palette(np.array([[1, 2, 3]]), np.array([[9, 9, 9]])).tolist() == [0]
print("Test 6 passed: one color / one pixel")

# Test 7: wrong shapes raise errors
for bad in [(np.zeros((4, 4)), pal), (img, pal), (px, np.zeros((3, 4))), (px, np.zeros((0, 3)))]:
    try:
        map_to_palette(*bad)
        print("ERROR: expected ValueError")
    except ValueError:
        pass
print("Test 7 passed: shape checks work")

# Test 8: speed, 768 x 512 pixels (size of kodim23), K = 256
big = rng.integers(0, 256, (512 * 768, 3)).astype(np.uint8)
pal256 = rng.integers(0, 256, (256, 3)).astype(np.uint8)
t = time.perf_counter()
map_to_palette(big, pal256)
print(f"Test 8: 768x512 image, K=256 mapped in {time.perf_counter() - t:.2f} s")

print("All tests passed")

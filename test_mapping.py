"""Tests for map_to_palette (Phase C)."""
import time
import numpy as np
from mapping import map_to_palette

pal = np.array([[0, 0, 0], [255, 0, 0], [0, 0, 255], [255, 255, 255]], dtype=np.uint8)

# Test 1: hand-checked pixels
px = np.array([[10, 10, 10], [200, 30, 20], [20, 40, 230], [240, 250, 245]], dtype=np.uint8)
out, idx = map_to_palette(px, pal, return_indices=True)
assert idx.tolist() == [0, 1, 2, 3]
print("Test 1 passed: nearest colors are correct")

# Test 2: palette colors map to themselves
assert (map_to_palette(pal, pal) == pal).all()
print("Test 2 passed: palette colors stay the same")

# Test 3: (H, W, 3) input keeps its shape, output is uint8 and uses only palette colors
rng = np.random.default_rng(0)
img = rng.integers(0, 256, (20, 30, 3)).astype(np.uint8)
out, idx = map_to_palette(img, pal, return_indices=True)
assert out.shape == img.shape and idx.shape == (20, 30) and out.dtype == np.uint8
assert set(map(tuple, out.reshape(-1, 3))) <= set(map(tuple, pal))
print("Test 3 passed: shape, dtype and palette colors")

# Test 4: same result as a simple loop over every pixel
slow = [int(np.argmin(((pal.astype(int) - q) ** 2).sum(axis=1))) for q in img.reshape(-1, 3).astype(int)]
assert idx.reshape(-1).tolist() == slow
print("Test 4 passed: same result as the pixel-by-pixel loop")

# Test 5: no uint8 overflow (0 - 255 must not wrap around)
r = map_to_palette(np.array([[0, 0, 0]], np.uint8), np.array([[255, 255, 255], [10, 10, 10]], np.uint8))
assert r.tolist() == [[10, 10, 10]]
print("Test 5 passed: no uint8 overflow")

# Test 6: one color palette, one pixel image
assert map_to_palette(np.array([[1, 2, 3]]), np.array([[9, 9, 9]])).tolist() == [[9, 9, 9]]
print("Test 6 passed: one color / one pixel")

# Test 7: wrong shapes raise errors
for bad in [(np.zeros((4, 4)), pal), (img, np.zeros((3, 4))), (img, np.zeros((0, 3)))]:
    try:
        map_to_palette(*bad)
        print("ERROR: expected ValueError")
    except ValueError:
        pass
print("Test 7 passed: shape checks work")

# Test 8: speed, 768 x 512 image (size of kodim23), K = 256
big = rng.integers(0, 256, (512, 768, 3)).astype(np.uint8)
pal256 = rng.integers(0, 256, (256, 3)).astype(np.uint8)
t = time.perf_counter()
map_to_palette(big, pal256)
print(f"Test 8: 768x512 image, K=256 mapped in {time.perf_counter() - t:.2f} s")

print("All tests passed")

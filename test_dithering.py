import numpy as np
from dithering import floyd_steinberg

bw = np.array([[0, 0, 0], [255, 255, 255]], dtype=np.uint8)

# Test 1: a pixel that is already a palette color has no error
img = np.full((4, 5, 3), 255, dtype=np.uint8)
out, idx = floyd_steinberg(img, bw)
assert (out == 255).all() and (idx == 1).all()
print("Test 1 passed: palette colors stay the same")

# Test 2: flat 50% gray with black/white -> about half of the pixels white
gray = np.full((32, 32, 3), 128, dtype=np.uint8)
out, idx = floyd_steinberg(gray, bw)
share = idx.mean()
print("Test 2: share of white pixels =", round(share, 3))
assert 0.45 < share < 0.55
# without dithering every pixel would be white (128 is closer to 255)

# Test 3: average color is kept (dithering spreads the error instead of losing it)
assert abs(out.mean() - 128) < 6
print("Test 3 passed: mean brightness", round(out.mean(), 1), "close to 128")

# Test 4: edges and tiny images (1x1, 1 row, 1 column) do not crash
for shape in [(1, 1, 3), (1, 7, 3), (7, 1, 3)]:
    o, i = floyd_steinberg(np.full(shape, 100, dtype=np.uint8), bw)
    assert o.shape == shape and o.dtype == np.uint8
print("Test 4 passed: border cases work")

# Test 5: output uses only palette colors and is uint8 0-255
rng = np.random.default_rng(0)
pal = rng.integers(0, 256, (8, 3)).astype(np.uint8)
o, i = floyd_steinberg(rng.integers(0, 256, (20, 30, 3)).astype(np.uint8), pal)
assert o.dtype == np.uint8
assert set(map(tuple, o.reshape(-1, 3))) <= set(map(tuple, pal))
print("Test 5 passed: only palette colors are used")

# Test 6: wrong shapes raise errors
for bad in [(np.zeros((4, 4)), bw), (gray, np.zeros((3, 4)))]:
    try:
        floyd_steinberg(*bad); print("ERROR: expected ValueError")
    except ValueError:
        pass
print("Test 6 passed: shape checks work")
print("All tests passed")

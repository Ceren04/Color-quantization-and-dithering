"""Phase D: Floyd-Steinberg error diffusion dithering (Floyd and Steinberg, 1976)."""
import numpy as np


def nearest_palette_index(color, palette):
    """Index of the palette color closest to `color` (squared RGB distance, as in Phase C)."""
    diff = palette - color                 # (K, 3)
    dist = (diff * diff).sum(axis=1)       # (K,)
    return int(dist.argmin())


def floyd_steinberg(image, palette):
    """
    Map an image to a palette with Floyd-Steinberg error diffusion.

    image   : (H, W, 3) uint8 RGB image, values 0-255
    palette : (K, 3) palette, values 0-255 (output of to_8bit)

    Returns (dithered, indices):
        dithered : (H, W, 3) uint8 image that uses only palette colors
        indices  : (H, W) palette row chosen for every pixel
    """
    image = np.asarray(image)
    palette = np.asarray(palette, dtype=np.float64)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image must have shape (H, W, 3), got {image.shape}")
    if palette.ndim != 2 or palette.shape[1] != 3 or len(palette) == 0:
        raise ValueError(f"palette must have shape (K, 3) with K >= 1, got {palette.shape}")

    # float copy: errors can push values below 0 or above 255
    work = image.astype(np.float64)
    h, w, _ = work.shape
    indices = np.empty((h, w), dtype=np.int32)

    for y in range(h):
        for x in range(w):
            old = np.clip(work[y, x], 0, 255)   # keep the value inside 0-255
            k = nearest_palette_index(old, palette)
            indices[y, x] = k
            error = old - palette[k]          # what we lost at this pixel

            # spread the error to the neighbors that are not processed yet
            #            pixel   7/16
            #     3/16   5/16    1/16
            if x + 1 < w:
                work[y, x + 1] += error * 7 / 16
            if y + 1 < h:
                if x > 0:
                    work[y + 1, x - 1] += error * 3 / 16
                work[y + 1, x] += error * 5 / 16
                if x + 1 < w:
                    work[y + 1, x + 1] += error * 1 / 16

    dithered = palette[indices]
    dithered = np.clip(np.round(dithered), 0, 255).astype(np.uint8)
    return dithered, indices

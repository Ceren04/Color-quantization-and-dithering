"""Phase C: map every pixel to the nearest palette color (Heckbert, 1982)."""
import numpy as np


def map_to_palette(pixels, palette, chunk_size=65536):
    """
    Find the nearest palette color for every pixel.

    pixels  : (N, 3) array, values 0-255
    palette : (K, 3) array, values 0-255 (the output of to_8bit)
    Returns indices: (N,) array; indices[i] is the row of the palette closest to pixel i.

    Distance is the squared RGB distance (dr^2 + dg^2 + db^2), the same metric as
    nearest_palette_index in dithering.py. The square root is left out because it
    does not change which color is the nearest. On a tie the smaller index wins.
    """
    pixels = np.asarray(pixels)
    palette = np.asarray(palette)
    if pixels.ndim != 2 or pixels.shape[1] != 3:
        raise ValueError(f"pixels must have shape (N, 3), got {pixels.shape}")
    if palette.ndim != 2 or palette.shape[1] != 3 or len(palette) == 0:
        raise ValueError(f"palette must have shape (K, 3) with K >= 1, got {palette.shape}")

    # float: uint8 would overflow when we subtract and square
    pixels = pixels.astype(np.float64)
    palette = palette.astype(np.float64)

    # ||p - c||^2 = ||p||^2 - 2 p.c + ||c||^2
    # ||p||^2 is the same for every palette color, so it does not change the argmin.
    # p.c for all pixels and colors is one matrix product (chunk, 3) @ (3, K).
    pal_sq = (palette * palette).sum(axis=1)                  # (K,)
    indices = np.empty(len(pixels), dtype=np.int32)
    # chunks keep the (chunk, K) distance table small in memory
    for start in range(0, len(pixels), chunk_size):
        block = pixels[start:start + chunk_size]              # (chunk, 3)
        dist = pal_sq[None, :] - 2.0 * (block @ palette.T)    # (chunk, K)
        indices[start:start + chunk_size] = dist.argmin(axis=1)
    return indices

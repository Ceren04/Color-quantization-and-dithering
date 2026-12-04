"""Phase C: map every pixel to the nearest palette color (Heckbert, 1982)."""
import numpy as np


def map_to_palette(pixels, palette, return_indices=False, batch_size=65536):
    """
    Replace every pixel with the nearest palette color.

    pixels  : (N, 3) or (H, W, 3) RGB values 0-255
    palette : (K, 3) palette, values 0-255 (use to_8bit on the Task 5 palette first)
    Returns the mapped pixels, same shape as the input, dtype uint8.
    With return_indices=True it returns (mapped, indices); indices has shape (N,) or (H, W).

    Distance is the squared RGB distance (dr^2 + dg^2 + db^2), the same metric as
    nearest_palette_index in dithering.py. The square root is left out because it
    does not change which color is the nearest. On a tie the smaller index wins.
    """
    pixels = np.asarray(pixels)
    palette = np.asarray(palette)
    if pixels.ndim not in (2, 3) or pixels.shape[-1] != 3:
        raise ValueError(f"pixels must have shape (N, 3) or (H, W, 3), got {pixels.shape}")
    if palette.ndim != 2 or palette.shape[1] != 3 or len(palette) == 0:
        raise ValueError(f"palette must have shape (K, 3) with K >= 1, got {palette.shape}")

    shape = pixels.shape
    # float: uint8 would overflow when we subtract and square
    flat = pixels.reshape(-1, 3).astype(np.float64)
    pal = palette.astype(np.float64)

    # ||p - c||^2 = ||p||^2 - 2 p.c + ||c||^2
    # ||p||^2 is the same for every palette color, so it does not change the argmin.
    # p.c for all pixels and colors is one matrix product (B, 3) @ (3, K).
    pal_sq = (pal * pal).sum(axis=1)                       # (K,)
    indices = np.empty(len(flat), dtype=np.int32)
    # batches keep the (B, K) distance table small in memory
    for start in range(0, len(flat), batch_size):
        chunk = flat[start:start + batch_size]             # (B, 3)
        dist = pal_sq[None, :] - 2.0 * (chunk @ pal.T)     # (B, K)
        indices[start:start + batch_size] = dist.argmin(axis=1)

    pal8 = np.clip(np.round(pal), 0, 255).astype(np.uint8)
    mapped = pal8[indices].reshape(shape)
    if return_indices:
        return mapped, indices.reshape(shape[:-1])
    return mapped

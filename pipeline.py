import sys
from pathlib import Path
import numpy as np
from PIL import Image

from gorev1 import load_rgb_image, flatten_pixels
from task2_quantization import quantize_and_histogram, to_8bit
from task4_split import split_box
from task5_orchestration import run_median_cut
from mapping import map_to_palette
from dithering import floyd_steinberg
from metrics import compute_mse, compute_psnr, count_unique_colors, measure_step


def bounding_box(colors):
    colors = np.asarray(colors)
    if colors.ndim != 2 or colors.shape[1] != 3:
        raise ValueError(f"Expected an array of shape (M, 3), got {colors.shape}")
    if colors.shape[0] == 0:
        raise ValueError("Cannot compute the bounding box of an empty color list.")
    mins = colors.min(axis=0).astype(int)
    maxs = colors.max(axis=0).astype(int)
    return mins, maxs


def axis_ranges(colors):
    mins, maxs = bounding_box(colors)
    return maxs - mins


def find_split_axis(colors):
    ranges = axis_ranges(colors)
    return int(np.argmax(ranges))


def main():
    img_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("kodim23.png")
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 16

    orig_img = load_rgb_image(img_path)
    h, w, _ = orig_img.shape
    pixels = flatten_pixels(orig_img)

    colors5, counts = quantize_and_histogram(pixels)

    palette5, mc_time = measure_step(
        run_median_cut,
        colors5,
        counts,
        K=K,
        find_split_axis_fn=find_split_axis,
        split_box_fn=split_box,
    )
    palette8 = to_8bit(palette5)

    def run_no_dither():
        idx = map_to_palette(pixels, palette8)
        return palette8[idx].reshape(h, w, 3).astype(np.uint8)

    no_dither_img, map_time = measure_step(run_no_dither)
    (dither_img, _), dither_time = measure_step(floyd_steinberg, orig_img, palette8)

    mse_no = compute_mse(orig_img, no_dither_img)
    psnr_no = compute_psnr(mse_no)

    mse_di = compute_mse(orig_img, dither_img)
    psnr_di = compute_psnr(mse_di)

    Image.fromarray(no_dither_img).save("cikti_no_dither.png")
    Image.fromarray(dither_img).save("cikti_dither.png")

    print(f"Görsel: {img_path} ({w}x{h}), K={K}")
    print(f"Median Cut süresi: {mc_time:.6f} sn | Palet benzersiz renk: {count_unique_colors(palette8)}")
    print(f"[Dithering Yok] Süre: {map_time:.6f} sn | MSE: {mse_no:.2f} | PSNR: {psnr_no:.2f} dB | Renk: {count_unique_colors(no_dither_img)}")
    print(f"[Floyd-Steinberg] Süre: {dither_time:.6f} sn | MSE: {mse_di:.2f} | PSNR: {psnr_di:.2f} dB | Renk: {count_unique_colors(dither_img)}")


if __name__ == "__main__":
    main()
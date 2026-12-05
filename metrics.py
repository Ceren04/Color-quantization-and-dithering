import time
import numpy as np


def compute_mse(original: np.ndarray, processed: np.ndarray) -> float:
    """
    İki görüntü arasındaki ortalama kare hatayı (MSE) hesaplar.
    Düşük değer = orijinal görüntüye daha yakın.
    """
    orig_f = np.asarray(original, dtype=np.float64)
    proc_f = np.asarray(processed, dtype=np.float64)

    if orig_f.shape != proc_f.shape:
        raise ValueError(f"Boyutlar uyuşmuyor: {orig_f.shape} vs {proc_f.shape}")

    # Her piksel ve kanal için (fark)^2 ortalaması
    return float(np.mean((orig_f - proc_f) ** 2))


def compute_psnr(mse: float, max_pixel: float = 255.0) -> float:
    """
    MSE değerinden PSNR (Peak Signal-to-Noise Ratio) hesaplar.
    Yüksek değer = daha az bozulma. Görüntüler birebir aynıysa 'inf' döner.
    """
    if mse == 0.0:
        return float("inf")
    if mse < 0.0:
        raise ValueError("MSE negatif olamaz.")

    return float(20.0 * np.log10(max_pixel / np.sqrt(mse)))


def count_unique_colors(image: np.ndarray) -> int:
    """
    Görüntüdeki (H, W, 3) veya (N, 3) piksellerde kaç farklı RGB rengi olduğunu sayar.
    """
    arr = np.asarray(image)
    pixels = arr.reshape(-1, arr.shape[-1])
    unique_pixels = np.unique(pixels, axis=0)
    return int(len(unique_pixels))


def measure_step(func, *args, **kwargs):
    """
    Verilen fonksiyonu çalıştırır ve (sonuç, geçen_süre_saniye) döndürür.
    """
    start = time.perf_counter()
    result = func(*args, **kwargs)
    elapsed_sec = time.perf_counter() - start
    return result, elapsed_sec


if __name__ == "__main__":
    # Basit kendi kendine test
    dummy_orig = np.full((10, 10, 3), 120, dtype=np.uint8)
    dummy_same = dummy_orig.copy()
    dummy_diff = np.full((10, 10, 3), 130, dtype=np.uint8)

    mse_same = compute_mse(dummy_orig, dummy_same)
    psnr_same = compute_psnr(mse_same)
    print(f"Aynı görüntü -> MSE: {mse_same}, PSNR: {psnr_same}")

    (_, elapsed), step_time = measure_step(
        measure_step, compute_mse, dummy_orig, dummy_diff
    )
    mse_diff = compute_mse(dummy_orig, dummy_diff)
    psnr_diff = compute_psnr(mse_diff)
    print(f"Farklı görüntü -> MSE: {mse_diff}, PSNR: {psnr_diff}, Renk sayısı: {count_unique_colors(dummy_diff)}")
    print(f"Ölçüm süresi: {step_time:.6f} sn")
from __future__ import annotations

import os
import numpy as np
import cv2
import matplotlib.pyplot as plt

from utils import (
    save_hist, save_original, save_gray, save_gray_hist,
    save_comparison, load_image, prepare_out_dir,
)


def median_filter_manual(image: np.ndarray, ksize: int = 3) -> np.ndarray:
    """
    """
    assert ksize % 2 == 1, "ksize должен быть нечётным"
    pad = ksize // 2

    single_channel = (image.ndim == 2)
    if single_channel:
        image = image[:, :, None]

    H, W, C = image.shape
    out = np.empty_like(image)

    for c in range(C):
        ch = image[:, :, c].astype(np.float64)
        padded = np.pad(ch, pad, mode='reflect')
        windows = np.lib.stride_tricks.sliding_window_view(padded, (ksize, ksize))
        # windows: (H, W, ksize, ksize) — медиана по последним двум осям
        med = np.median(windows, axis=(-1, -2))
        out[:, :, c] = med

    out = np.clip(out, 0, 255).astype(np.uint8)
    return out[:, :, 0] if single_channel else out



def median_filter_cv(image: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Стандартная библиотека: cv2.medianBlur."""
    return cv2.medianBlur(image, ksize)



def add_impulse_noise(image: np.ndarray, p: float = 0.05,
                      salt: bool = True, pepper: bool = True,
                      seed: int | None = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = image.copy()
    H, W = image.shape[:2]
    total = H * W
    n_noise = int(total * p)

    ys = rng.integers(0, H, size=n_noise)
    xs = rng.integers(0, W, size=n_noise)

    if salt and pepper:
        is_salt = rng.random(n_noise) < 0.5
    elif salt:
        is_salt = np.ones(n_noise, dtype=bool)
    elif pepper:
        is_salt = np.zeros(n_noise, dtype=bool)
    else:
        raise ValueError("Нужно указать хотя бы salt=True или pepper=True")

    if out.ndim == 2:
        out[ys[is_salt], xs[is_salt]] = 255
        out[ys[~is_salt], xs[~is_salt]] = 0
    else:
        out[ys[is_salt], xs[is_salt], :] = 255
        out[ys[~is_salt], xs[~is_salt], :] = 0

    return out



def median_pipeline(image_path,
                    ksize: int = 3,
                    noise_p: float = 0.05,
                    output_root='datacet/result/lab1/median'):
    """Полный пайплайн медианного фильтра с шумовой демонстрацией."""

    img_bgr, img_rgb, gray = load_image(image_path)
    out_dir = prepare_out_dir(image_path, output_root)

    save_original(out_dir, img_rgb, prefix='01')
    save_gray(out_dir, gray, prefix='02')
    save_gray_hist(out_dir, gray, prefix='03')

    # --- медиана на чистом ---
    my_clean = median_filter_manual(gray, ksize=ksize)
    cv_clean = median_filter_cv(gray, ksize=ksize)

    diff_clean = np.abs(my_clean.astype(int) - cv_clean.astype(int))
    print(f"[median] {image_path}")
    print(f"  Чистое: макс. отличие от cv2.medianBlur: {diff_clean.max()}, "
          f"среднее: {diff_clean.mean():.4f}")

    save_comparison(
        out_dir, '04_clean_comparison.png',
        images=[gray, my_clean, cv_clean],
        titles=['Серое', f'Своя медиана k={ksize}', f'cv2.medianBlur k={ksize}'],
        cmaps=['gray', 'gray', 'gray'],
    )

    # --- импульсный шум ---
    gray_noisy = add_impulse_noise(gray, p=noise_p, salt=True, pepper=True)

    save_comparison(
        out_dir, '05_noisy.png',
        images=[gray_noisy],
        titles=[f'Импульсный шум (p={noise_p})'],
        cmaps=['gray'],
        figsize=(8, 6),
    )

    save_hist(
        os.path.join(out_dir, '06_hist_noisy.png'),
        title='Гистограмма яркости (импульсный шум)',
        xlabel='Яркость (0 - 255)',
        data=gray_noisy,
        color='crimson',
    )

    # --- медиана на шумном ---
    my_den = median_filter_manual(gray_noisy, ksize=ksize)
    cv_den = median_filter_cv(gray_noisy, ksize=ksize)

    diff_den = np.abs(my_den.astype(int) - cv_den.astype(int))
    print(f"  Шумное: макс. отличие от cv2.medianBlur: {diff_den.max()}, "
          f"среднее: {diff_den.mean():.4f}")

    save_comparison(
        out_dir, '07_denoise_comparison.png',
        images=[gray_noisy, my_den, cv_den],
        titles=[f'Шум (p={noise_p})', f'Своя медиана k={ksize}', f'cv2.medianBlur k={ksize}'],
        cmaps=['gray', 'gray', 'gray'],
    )


    save_hist(
        os.path.join(out_dir, '08_hist_denoised.png'),
        title=f'Гистограмма яркости (после медианы k={ksize})',
        xlabel='Яркость (0 - 255)',
        data=my_den,
        color='seagreen',
    )

    # --- вход (шумное) и чистые результаты ---
    cv2.imwrite(os.path.join(out_dir, '09_input_noisy.png'), gray_noisy)
    cv2.imwrite(os.path.join(out_dir, '10_result_manual.png'), my_den)
    cv2.imwrite(os.path.join(out_dir, '11_result_cv.png'), cv_den)

    print(f"  Все результаты сохранены в: {out_dir}")
    return out_dir


if __name__ == '__main__':
    for i in range(1, 12):
        path = f'datacet/lab1/{i}.jpg'
        if not os.path.exists(path):
            print(f"Пропуск (нет файла): {path}")
            continue
        print(f"\n=== Медианный фильтр: {path} ===")
        median_pipeline(path, ksize=3, noise_p=0.05)
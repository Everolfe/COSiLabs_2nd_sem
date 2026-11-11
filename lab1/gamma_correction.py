from __future__ import annotations

import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image

from utils import (
    save_hist, save_original, load_image, prepare_out_dir, save_fig,
)


def gamma_correct(image: np.ndarray, c: float, gamma: float) -> np.ndarray:
    """
    гамма-коррекция: g = c * f**gamma.

    c : Масштабный коэффициент (обычно ~1.0).
    gamma : Показатель степени:
            gamma < 1 — осветляет (растягивает тёмные тона),
            gamma > 1 — затемняет (растягивает светлые тона),
            gamma = 1 — линейное преобразование (g = c * f).

    """
    # перевод в float и нормировка
    f = image.astype(np.float64) / 255.0

    g = c * np.power(f, gamma)

    # обрезка
    g = np.clip(g, 0.0, 1.0)
    return (g * 255.0).astype(np.uint8)


def gamma_lut_cv(c: float, gamma: float) -> np.ndarray:
    """LUT (Look Up Tables) для cv2.LUT."""
    i = np.arange(256, dtype=np.float64) / 255.0
    g = np.clip(c * np.power(i, gamma), 0.0, 1.0)
    return (g * 255.0).astype(np.uint8)

# ---------- Ввод параметров ----------

def ask_params() -> tuple[float, float]:
    while True:
        try:
            c = float(input("Введите коэффициент c (например, 1.0): ").strip())
            gamma = float(input("Введите gamma (например, 0.5 — светлее, 2.0 — темнее): ").strip())
            if c <= 0:
                print("  ! c должно быть > 0, попробуйте снова.")
                continue
            if gamma <= 0:
                print("  ! gamma должно быть > 0, попробуйте снова.")
                continue
            return c, gamma
        except ValueError:
            print("  ! Нужно ввести число, попробуйте снова.")



def gamma_correction_pipeline(image_path,
                              c: float = 1.0,
                              gamma: float = 0.5,
                              output_root='datacet/result/lab1/gamma_correction'):

    img_bgr, img_rgb, _ = load_image(image_path)
    out_dir = prepare_out_dir(image_path, output_root)

    save_original(out_dir, img_rgb, prefix='01')

    save_hist(
        os.path.join(out_dir, '02_hist_original.png'),
        title='Гистограмма яркости (оригинал, RGB)',
        xlabel='Яркость (0 - 255)',
        data=img_rgb,
        color='steelblue',
    )

    my_result = gamma_correct(img_rgb, c, gamma)
    cv_result = cv2.LUT(img_rgb, gamma_lut_cv(c, gamma))

    diff_cv = np.abs(my_result.astype(int) - cv_result.astype(int))
    print(f"[gamma] {image_path}")
    print(f"  Макс. отличие от cv2.LUT: {diff_cv.max()}, "
          f"среднее: {diff_cv.mean():.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(img_rgb);   axes[0].set_title('Оригинал');                      axes[0].axis('off')
    axes[1].imshow(my_result); axes[1].set_title(f'Своя: c={c}, γ={gamma}');       axes[1].axis('off')
    axes[2].imshow(cv_result); axes[2].set_title(f'cv2.LUT: c={c}, γ={gamma}');    axes[2].axis('off')
    fig.tight_layout()
    save_fig(os.path.join(out_dir, '03_comparison.png'), fig)

    save_hist(
        os.path.join(out_dir, '04_hist_corrected.png'),
        title=f'Гистограмма яркости (после гамма, c={c}, γ={gamma})',
        xlabel='Яркость (0 - 255)',
        data=my_result,
        color='darkorange',
    )

    Image.fromarray(my_result).save(os.path.join(out_dir, '05_result_manual.png'))
    Image.fromarray(cv_result).save(os.path.join(out_dir, '06_result_cv_lut.png'))

    print(f"  Все результаты сохранены в: {out_dir}")
    return out_dir


if __name__ == '__main__':
    for i in range(1, 12):
        path = f'datacet/lab1/{i}.jpg'
        if not os.path.exists(path):
            print(f"Пропуск (нет файла): {path}")
            continue
        print(f"\n=== Гамма-коррекция: {path} ===")
        gamma_correction_pipeline(path, c=1.0, gamma=0.5)
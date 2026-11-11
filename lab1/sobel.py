from __future__ import annotations

import os
import numpy as np
import cv2

from utils import (
    save_hist, save_original, save_gray, save_gray_hist,
    save_comparison, load_image, prepare_out_dir,
)


# Ядра Собеля
SOBEL_H1 = np.array([[ 1,  0, -1],
                     [ 2,  0, -2],
                     [ 1,  0, -1]], dtype=np.float64)   # горизонтальные перепады

SOBEL_H2 = np.array([[-1, -2, -1],
                     [ 0,  0,  0],
                     [ 1,  2,  1]], dtype=np.float64)   # вертикальные перепады



def _convolve2d_same(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    Своя свёртка с ядром k×k без cv2.filter2D.
    Использует скользящее окно через np.lib.stride_tricks.sliding_window_view.
    На границах — режим 'reflect' (зеркальное отражение, см. методичку).
    """
    kh, kw = kernel.shape
    assert kh == kw and kh % 2 == 1, "Ядро должно быть нечётным и квадратным"

    pad = kh // 2 # сколько надо добавить пикселей чтобы размер изображения не уменьшился
    padded = np.pad(image.astype(np.float64), pad, mode='reflect')

    # окно (H, W, kh, kw)
    # проход по каждому пикселю и получает окно
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))

    # поэлементное умножение на ядро и суммирование
    return np.einsum('ijkl,kl->ij', windows, kernel)


def sobel_manual(gray: np.ndarray, use_abs: bool = False) -> np.ndarray:
    """
    use_abs : если True, отклик считается как |P| + |Q|
            иначе sqrt(P^2 + Q^2) — «настоящий» отклик.
    """
    g = gray.astype(np.float64) # перевод в float чтобы избежать мусор

    P = _convolve2d_same(g, SOBEL_H1) # свертка по горизонтали
    Q = _convolve2d_same(g, SOBEL_H2) # свертка по вертикали

    # сложение
    S = (np.abs(P) + np.abs(Q)) if use_abs else np.sqrt(P * P + Q * Q)

    # нормировка
    S = np.clip(S, 0, None)
    if S.max() > 0:
        S = S / S.max() * 255.0
    return S.astype(np.uint8)



def sobel_cv(gray: np.ndarray) -> np.ndarray:
    """Стандартная библиотека: cv2.Sobel + cv2.magnitude."""
    # cv2.CV_64F - чтоб результат вернулся в float
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

    #сложение (sqrt(gx^2+gy^2))
    mag = cv2.magnitude(gx, gy)

    # нормировка
    mag = np.clip(mag, 0, None)
    if mag.max() > 0:
        mag = mag / mag.max() * 255.0
    return mag.astype(np.uint8)



# ---------- Пайплайн ----------

def sobel_pipeline(image_path, output_root='datacet/result/lab1/sobel'):
    """Полный пайплайн: своя vs cv2.Sobel, границы + сравнения + отличия."""

    img_bgr, img_rgb, gray = load_image(image_path)
    out_dir = prepare_out_dir(image_path, output_root)

    save_original(out_dir, img_rgb, prefix='01')
    save_gray(out_dir, gray, prefix='02')
    save_gray_hist(out_dir, gray, prefix='03')

    my_res = sobel_manual(gray, use_abs=False)
    cv_res = sobel_cv(gray)

    diff_cv = np.abs(my_res.astype(int) - cv_res.astype(int))
    print(f"[sobel] {image_path}")
    print(f"  Макс. отличие от cv2.Sobel: {diff_cv.max()}, "
          f"среднее: {diff_cv.mean():.4f}")

    save_comparison(
        out_dir, '04_comparison.png',
        images=[gray, my_res, cv_res],
        titles=['Серое', 'Своя (√(P²+Q²))', 'cv2.Sobel'],
        cmaps=['gray', 'gray', 'gray'],
    )

    save_hist(
        os.path.join(out_dir, '05_hist_edges.png'),
        title='Гистограмма яркости карты границ',
        xlabel='Яркость (0 - 255)',
        data=my_res,
        color='darkorange',
    )

    cv2.imwrite(os.path.join(out_dir, '07_edges_manual.png'), my_res)
    cv2.imwrite(os.path.join(out_dir, '08_edges_cv.png'), cv_res)

    print(f"  Все результаты сохранены в: {out_dir}")
    return out_dir


if __name__ == '__main__':
    for i in range(1, 12):
        path = f'datacet/lab1/{i}.jpg'
        if not os.path.exists(path):
            print(f"Пропуск (нет файла): {path}")
            continue
        print(f"\n=== Собель: {path} ===")
        sobel_pipeline(path)
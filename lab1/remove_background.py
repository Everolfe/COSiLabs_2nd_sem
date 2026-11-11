import os
import numpy as np
import cv2
import matplotlib.pyplot as plt

from utils import (
    save_fig, save_hist, save_original, save_gray, save_gray_hist,
    save_comparison, load_image, prepare_out_dir,
)



def remove_background(image_path, output_root='datacet/result/lab1/remove_background'):
    """Полный пайплайн удаления фона по «синему» признаку."""

    img_bgr, img_rgb, gray_cv = load_image(image_path)
    out_dir = prepare_out_dir(image_path, output_root)

    # метаданные
    print(f"Shape: {img_bgr.shape}")
    print(f"dtype: {img_bgr.dtype}")
    print(f"min/max: {img_bgr.min()}/{img_bgr.max()}")

    # 01 — исходное изображение
    save_original(out_dir, img_rgb, prefix='01')

    # --- ручное и cv2 серое ---
    B = img_bgr[:, :, 0].astype(np.float32)
    G = img_bgr[:, :, 1].astype(np.float32)
    R = img_bgr[:, :, 2].astype(np.float32)

    gray_manual = 0.3 * R + 0.59 * G + 0.11 * B
    gray_manual = np.clip(gray_manual, 0, 255).astype(np.uint8)

    diff = cv2.absdiff(gray_manual, gray_cv)
    print(f"Максимальная разница: {diff.max()}")
    print(f"Средняя разница: {diff.mean():.4f}")

    # 02 — сравнение серых
    save_comparison(
        out_dir, '02_gray_comparison.png',
        images=[gray_manual, gray_cv, diff],
        titles=['Вручную', 'cv2.cvtColor', 'Разница'],
        cmaps=['gray', 'gray', 'gray'],
        figsize=(14, 5),
    )

    # 03 — гистограмма серого
    save_hist(
        os.path.join(out_dir, '03_hist_gray.png'),
        title='Гистограмма яркости (серое изображение)',
        xlabel='Яркость (0 - 255)',
        data=gray_cv,
        color='steelblue',
    )

    # --- бинаризация (чисто проверить как работает) ---
    thresh_val, binary = cv2.threshold(gray_cv, 0, 255,
                                       cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    print(f"Otsu порог: {thresh_val}")

    save_comparison(
        out_dir, '04_otsu_binary.png',
        images=[gray_cv, binary],
        titles=['Серое', f'Бинаризация (порог={thresh_val})'],
        cmaps=['gray', 'gray'],
        figsize=(12, 5),
    )

    # --- каналы B, G, R ---
    B_ch, G_ch, R_ch = cv2.split(img_bgr)

    save_comparison(
        out_dir, '05_channels.png',
        images=[B_ch, G_ch, R_ch],
        titles=['Канал B (синий)', 'Канал G (зелёный)', 'Канал R (красный)'],
        cmaps=['gray', 'gray', 'gray'],
        figsize=(18, 6),
    )

    # 06-08 — гистограммы каналов
    save_hist(os.path.join(out_dir, '06_hist_B.png'),
              'Гистограмма канала B', 'Яркость (0 - 255)', B_ch, 'blue')
    save_hist(os.path.join(out_dir, '07_hist_G.png'),
              'Гистограмма канала G', 'Яркость (0 - 255)', G_ch, 'green')
    save_hist(os.path.join(out_dir, '08_hist_R.png'),
              'Гистограмма канала R', 'Яркость (0 - 255)', R_ch, 'red')

    # --- blueness ---
    img_blur = cv2.GaussianBlur(img_bgr, (9, 9), 0)
    B_b = img_blur[:, :, 0].astype(np.int16)
    R_b = img_blur[:, :, 2].astype(np.int16)
    # в делаем разность каналов
    # отрицательные переходят в 0 (т.е черный)
    blueness = np.clip(B_b - R_b, 0, 255).astype(np.uint8)

    save_comparison(
        out_dir, '09_blueness.png',
        images=[blueness],
        titles=['Разность каналов B − R'],
        cmaps=['gray'],
        figsize=(8, 6),
    )

    # --- Бинаризация уже изменненгого ---
    # 0 для подбора порога
    thr, binary = cv2.threshold(blueness, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    print(f"Порог Otsu (blueness): {thr}")

    # --- морфология  тоже для тестов ---
    kernel_close = np.ones((9, 9), np.uint8)
    kernel_open = np.ones((15, 15), np.uint8)

    # сначала дилаация - эрозия
    binary_clean = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    # эрозия - дилатация
    binary_clean = cv2.morphologyEx(binary_clean, cv2.MORPH_OPEN, kernel_open)

    save_comparison(
        out_dir, '10_morphology.png',
        images=[binary, binary_clean],
        titles=['Otsu по blueness', 'После морфологии'],
        cmaps=['gray', 'gray'],
        figsize=(12, 6),
    )

    min_area = 40000 # число подгонялось может быть и меньше
    contours, _ = cv2.findContours(binary_clean, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE) # берет только концы на прямых участках
    binary_full = np.zeros_like(binary_clean)

    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        cv2.drawContours(binary_full, [c], -1, 255, thickness=cv2.FILLED)

    img_no_bg = cv2.bitwise_and(img_bgr, img_bgr, mask=binary_full)

    # 11 — маска + результат
    save_comparison(
        out_dir, '11_result.png',
        images=[binary_full, cv2.cvtColor(img_no_bg, cv2.COLOR_BGR2RGB)],
        titles=['Маска', 'Фон убран'],
        cmaps=['gray', None],
        figsize=(12, 6),
    )

    # --- чистые итоговые изображения ---
    cv2.imwrite(os.path.join(out_dir, '12_no_bg.png'), img_no_bg)
    cv2.imwrite(os.path.join(out_dir, '13_mask.png'), binary_full)
    cv2.imwrite(os.path.join(out_dir, '14_binary_blueness.png'), binary)

    print(f"\nВсе результаты сохранены в: {out_dir}")
    return out_dir


if __name__ == '__main__':
    for i in range(1, 12):
        path = f'datacet/lab1/{i}.jpg'
        if not os.path.exists(path):
            print(f"Пропуск (нет файла): {path}")
            continue
        print(f"\n=== remove_background: {path} ===")
        remove_background(path)
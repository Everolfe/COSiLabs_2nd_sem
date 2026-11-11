from __future__ import annotations

import os
import io
from concurrent.futures import ThreadPoolExecutor, wait
import numpy as np
import cv2

from lab2_utils import (
    prepare_lab2_out_dir,
    save_comparison_threadsafe,
    save_feature_space_plot,
)
from morphology import erode_manual, dilate_manual
from labeling import sequential_scanning_labeling, fill_holes_manual
from features import compute_object_features_manual
from clustering import (
    REFERENCE_CENTERS_RAW,
    compute_mean_and_covariance_manual,
    k_medians_manual,
)
from visualization import map_clusters_to_semantic_classes, colorize_objects_custom


# False — рисует 8 и 0 контуром (без заливки середины), True — закрашивает целиком
PAINT_FILLED_HOLES = False


def _process_single_image(image_path: str,
                          output_root: str = 'datacet/result/lab2',
                          num_feature_threads: int = 4) -> tuple[list[dict], str]:
    """
    Внутренняя функция обработки одного изображения (возвращает признаки и строку лога
    для синхронизированного вывода без перемешивания текста между потоками).
    """
    log_buf = io.StringIO()
    out_dir = prepare_lab2_out_dir(image_path, output_root)
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Не удалось загрузить: {image_path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    H, W = img_rgb.shape[:2]
    scale_factor = (H * W) / (1034 * 465)

    # 1. Выделение зеленых символов на синих карточках через разность G - B
    G = img_rgb[:, :, 1].astype(np.int16)
    B = img_rgb[:, :, 2].astype(np.int16)
    greenness = np.clip(G - B, 0, 255).astype(np.uint8)

    thr = 10
    binary_raw = (((greenness >= thr) & (G > 70)) * 255).astype(np.uint8)

    # 2. Связывающая дилатация (для группировки пунктирных штрихов птицы в один ID объекта)
    k_bridge = 7 if scale_factor < 4 else 25
    bridged_mask = dilate_manual(binary_raw, ksize=k_bridge, iterations=1)

    # Выделение связных областей (Алгоритм последовательного сканирования)
    min_final_area = max(120, int(350 * scale_factor))
    labels_bridged, num_objects = sequential_scanning_labeling(
        bridged_mask, min_area=min_final_area, rel_area_thresh=0.08
    )

    k_smooth = 3 if scale_factor < 4 else 5
    smooth_strokes = erode_manual(dilate_manual(binary_raw, ksize=k_smooth), ksize=k_smooth)
    stroke_mask = (binary_raw > 0) | (smooth_strokes > 0)

    labels_hollow = np.where(stroke_mask, labels_bridged, 0).astype(np.int32)

    labels_bridged_filled = fill_holes_manual(labels_bridged, num_objects)
    labels_filled_mask = erode_manual((labels_bridged_filled > 0).astype(np.uint8) * 255, ksize=k_bridge)
    labels_filled = np.where(labels_filled_mask > 0, labels_bridged_filled, labels_hollow).astype(np.int32)

    save_comparison_threadsafe(
        out_dir, '02_morphology_and_segmentation.png',
        images=[greenness, binary_raw, bridged_mask, labels_hollow],
        titles=['Признак G − B', f'Бинаризация (порог={thr})',
                f'Группировка штрихов (k={k_bridge})', f'Связные области (N={num_objects})'],
        cmaps=['gray', 'gray', 'gray', 'nipy_spectral'],
        figsize=(18, 5),
    )

    if num_objects == 0:
        log_buf.write(f"[!] На изображении {image_path} объекты не найдены.\n")
        return [], log_buf.getvalue()

    # 3. Многопоточное вычисление признаков объектов с внутренней синхронизацией
    features = compute_object_features_manual(
        labels_hollow, labels_filled, num_objects, img_rgb,
        num_feature_threads=num_feature_threads
    )

    # 4. Кластеризация k-medians по инвариантным признакам [Компактность C, Удлиненность √E]
    X_raw = np.array([[f['compactness'], f['axis_ratio']] for f in features], dtype=np.float64)

    if num_objects >= 3:
        mu, cov = compute_mean_and_covariance_manual(X_raw)
        std = np.sqrt(np.diag(cov))
        if np.any(std < 1e-3):
            mu, cov = compute_mean_and_covariance_manual(REFERENCE_CENTERS_RAW)
            std = np.sqrt(np.diag(cov))
    else:
        mu, cov = compute_mean_and_covariance_manual(REFERENCE_CENTERS_RAW)
        std = np.sqrt(np.diag(cov))

    X_norm = (X_raw - mu) / std
    init_ref_norm = (REFERENCE_CENTERS_RAW - mu) / std

    raw_clusters, centers_norm = k_medians_manual(X_norm, k=3, init_centers=init_ref_norm)

    cluster_to_sem = map_clusters_to_semantic_classes(centers_norm, mu, std)
    semantic_classes = np.array([cluster_to_sem[c] for c in raw_clusters], dtype=np.int32)

    log_buf.write(f"\n=== Вычисленные признаки объектов ({image_path}) ===\n")
    log_buf.write(f"{'ID':>2} | {'Площадь A':>10} | {'Периметр P':>10} | {'Компактн. C':>11} | "
                  f"{'Удлиненн. E':>11} | {' √E (A/B)':>9} | {'Угол θ°':>8} | {'Класс':>5}\n")
    log_buf.write("-" * 88 + "\n")
    for f, sem_cl in zip(features, semantic_classes):
        class_num = int(sem_cl) + 1
        f['class_num'] = class_num
        f['image_path'] = image_path
        log_buf.write(f"{f['id']:>2} | {f['area']:>10.0f} | {f['perimeter']:>10.0f} | {f['compactness']:>11.2f} | "
                      f"{f['elongation']:>11.2f} | {f['axis_ratio']:>9.2f} | {f['orientation_deg']:>8.1f} | "
                      f"{class_num:>5}\n")

    # 5. Раскраска объектов и сохранение графиков
    target_labels_for_paint = labels_filled if PAINT_FILLED_HOLES else labels_hollow
    colored_result, color_map_mpl = colorize_objects_custom(
        img_rgb, target_labels_for_paint, features, semantic_classes
    )

    save_feature_space_plot(out_dir, features, semantic_classes, color_map_mpl)

    save_comparison_threadsafe(
        out_dir, '06_final_clustering.png',
        images=[img_rgb, colored_result],
        titles=['Исходное без фона (ЛР1)', 'Кластеризация k-medians (3 класса)'],
        cmaps=[None, None],
        figsize=(14, 6),
    )

    cv2.imwrite(os.path.join(out_dir, '07_clustered_objects.png'),
                cv2.cvtColor(colored_result, cv2.COLOR_RGB2BGR))

    log_buf.write(f"Результаты сохранены в: {out_dir}\n")
    return features, log_buf.getvalue()


def lab2_pipeline(image_path: str, output_root: str = 'datacet/result/lab2') -> list[dict]:
    """Одиночный вызов для одного изображения (обратная совместимость с ноутбуком)."""
    features, log_text = _process_single_image(image_path, output_root=output_root)
    print(log_text, end='')
    return features


def _worker_process_group(group_items: list[tuple[int, str]],
                          output_root: str,
                          num_feature_threads: int) -> list[tuple[int, list[dict], str]]:
    """Функция рабочего потока, обрабатывающего свою группу изображений."""
    group_results = []
    for idx, path in group_items:
        feats, log_text = _process_single_image(
            path, output_root=output_root, num_feature_threads=num_feature_threads
        )
        group_results.append((idx, feats, log_text))
    return group_results


def run_lab2_parallel(image_paths: list[str],
                      output_root: str = 'datacet/result/lab2',
                      num_image_threads: int = 4,
                      num_feature_threads: int = 4) -> list[dict]:
    """
    Разбивает список изображений на группы между потоками (num_image_threads),
    внутри каждого изображения параллельно считает признаки (num_feature_threads)
    и синхронизирует результаты в единый упорядоченный массив в конце.
    """
    valid_items = [(idx, p) for idx, p in enumerate(image_paths) if os.path.exists(p)]
    if not valid_items:
        print("Нет доступных файлов для обработки.")
        return []

    n_workers = min(num_image_threads, len(valid_items))
    groups = [valid_items[i::n_workers] for i in range(n_workers)]

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = [
            executor.submit(_worker_process_group, grp, output_root, num_feature_threads)
            for grp in groups
        ]
        wait(futures)

        collected = []
        for fut in futures:
            collected.extend(fut.result())

    collected.sort(key=lambda item: item[0])

    all_features = []
    for _, feats, log_text in collected:
        print(log_text, end='')
        all_features.extend(feats)

    return all_features


if __name__ == '__main__':
    test_files = []
    for i in range(1, 12):
        candidate = f'datacet/result/lab1/remove_background/{i}/12_no_bg.png'
        if os.path.exists(candidate):
            test_files.append(candidate)

    run_lab2_parallel(test_files, num_image_threads=4, num_feature_threads=4)
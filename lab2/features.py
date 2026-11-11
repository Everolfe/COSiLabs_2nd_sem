from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
import numpy as np

from labeling import get_object_bboxes


def _compute_single_object_features(obj_id: int,
                                    bbox: tuple[int, int, int, int],
                                    labels_hollow: np.ndarray,
                                    labels_filled: np.ndarray,
                                    img_rgb: np.ndarray) -> dict:
    """
    Задача для отдельного потока: вычисляет все признаки одного объекта obj_id
    внутри его ограничивающего окна bbox = (y0, y1, x0, x1).
    """
    y0, y1, x0, x1 = bbox
    sub_filled = (labels_filled[y0:y1, x0:x1] == obj_id)
    sub_hollow = (labels_hollow[y0:y1, x0:x1] == obj_id)
    sub_rgb = img_rgb[y0:y1, x0:x1]

    # (2.1) Площадь: A = sum(I(x, y))
    y_local, x_local = np.nonzero(sub_filled)
    area = float(len(x_local))
    area_hollow = float(np.sum(sub_hollow))

    # Глобальные координаты пикселей объекта
    x_idx = x_local + x0
    y_idx = y_local + y0

    # (2.2) Центр масс: x_bar, y_bar
    x_bar = float(np.sum(x_idx) / area)
    y_bar = float(np.sum(y_idx) / area)

    # Периметр P (внутренняя граница при 4-связности, стр. 29)
    up = np.pad(sub_filled[:-1, :], ((1, 0), (0, 0)), constant_values=False)
    down = np.pad(sub_filled[1:, :], ((0, 1), (0, 0)), constant_values=False)
    left = np.pad(sub_filled[:, :-1], ((0, 0), (1, 0)), constant_values=False)
    right = np.pad(sub_filled[:, 1:], ((0, 0), (0, 1)), constant_values=False)

    inner_border = sub_filled & ~(up & down & left & right)
    perimeter = float(np.sum(inner_border))

    # (2.3) Компактность: C = P^2 / A
    compactness = (perimeter ** 2) / area

    # (2.4) Центральные моменты: m_20, m_02, m_11
    dx = x_idx - x_bar
    dy = y_idx - y_bar
    m20 = float(np.sum(dx ** 2))
    m02 = float(np.sum(dy ** 2))
    m11 = float(np.sum(dx * dy))

    # (2.5) Удлиненность (Elongation)
    rad = np.sqrt((m20 - m02) ** 2 + 4.0 * (m11 ** 2))
    denom = (m20 + m02 - rad)
    elongation = (m20 + m02 + rad) / denom if denom > 1e-9 else 1.0
    axis_ratio = float(np.sqrt(elongation))

    # (2.6) Ориентация главной оси инерции (в градусах)
    theta_rad = 0.5 * np.arctan2(2.0 * m11, m20 - m02)
    theta_deg = float(np.degrees(theta_rad))

    # Фотометрические признаки (стр. 31)
    pixels_rgb = sub_rgb[sub_hollow]
    mean_rgb = pixels_rgb.mean(axis=0) if len(pixels_rgb) > 0 else np.zeros(3)
    var_rgb = pixels_rgb.var(axis=0) if len(pixels_rgb) > 0 else np.zeros(3)

    return {
        'id': obj_id,
        'area': area,
        'area_hollow': area_hollow,
        'hole_ratio': area / max(area_hollow, 1.0),
        'x_bar': x_bar,
        'y_bar': y_bar,
        'perimeter': perimeter,
        'compactness': compactness,
        'm20': m20,
        'm02': m02,
        'm11': m11,
        'elongation': elongation,
        'axis_ratio': axis_ratio,
        'orientation_deg': theta_deg,
        'mean_G': float(mean_rgb[1]),
        'var_G': float(var_rgb[1]),
    }


def compute_object_features_manual(labels_hollow: np.ndarray,
                                   labels_filled: np.ndarray,
                                   num_objects: int,
                                   img_rgb: np.ndarray,
                                   num_feature_threads: int = 4) -> list[dict]:
    """
    Параллельное вычисление признаков всех объектов в пуле потоков с барьерной синхронизацией.
    """
    bboxes = get_object_bboxes(labels_filled, num_objects)
    if not bboxes:
        return []

    workers = min(num_feature_threads, len(bboxes))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(
                _compute_single_object_features,
                obj_id, bbox, labels_hollow, labels_filled, img_rgb
            )
            for obj_id, bbox in bboxes.items()
        ]
        # Барьер синхронизации: ждем завершения всех потоков признаков
        wait(futures)
        features_list = [f.result() for f in futures]

    features_list.sort(key=lambda item: item['id'])
    return features_list
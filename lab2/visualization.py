from __future__ import annotations

import numpy as np

from clustering import REFERENCE_CENTERS_RAW


def map_clusters_to_semantic_classes(centers_norm: np.ndarray,
                                     mu: np.ndarray,
                                     std: np.ndarray) -> dict[int, int]:
    """Сопоставляет найденные центры кластеров с эталонными классами 0, 1, 2."""
    ref_norm = (REFERENCE_CENTERS_RAW - mu) / std
    k = len(centers_norm)

    pairs = []
    for c_idx in range(k):
        for sem_idx in range(3):
            dist = float(np.sum(np.abs(centers_norm[c_idx] - ref_norm[sem_idx])))
            pairs.append((dist, c_idx, sem_idx))
    pairs.sort(key=lambda x: x[0])

    assigned_clusters = {}
    used_sem = set()
    for _, c_idx, sem_idx in pairs:
        if c_idx not in assigned_clusters and sem_idx not in used_sem:
            assigned_clusters[c_idx] = sem_idx
            used_sem.add(sem_idx)

    return assigned_clusters


def colorize_objects_custom(img_rgb: np.ndarray,
                            labels_for_painting: np.ndarray,
                            features: list[dict],
                            semantic_classes: np.ndarray) -> tuple[np.ndarray, dict[int, str]]:
    """
    Раскрашивает объекты в цвета классов:
    - Класс 1 (индекс 0): Золотой / Желтый (255, 215, 0)
    - Класс 2 (индекс 1): Фиолетовый / Пурпурный (185, 50, 255)
    - Класс 3 (индекс 2): Бирюзовый / Голубой (0, 220, 220)
    """
    color_map_rgb = {
        0: (255, 215, 0),    # Класс 1 — Золотой / Желтый
        1: (185, 50, 255),   # Класс 2 — Фиолетовый
        2: (0, 220, 220),    # Класс 3 — Бирюзовый / Голубой
    }
    color_map_mpl = {
        0: 'gold',
        1: 'darkorchid',
        2: 'darkturquoise',
    }

    result_rgb = (img_rgb.astype(np.float32) * 0.08).astype(np.uint8)

    for feat, sem_cl in zip(features, semantic_classes):
        obj_id = feat['id']
        mask = (labels_for_painting == obj_id)
        result_rgb[mask] = color_map_rgb[int(sem_cl)]

    return result_rgb, color_map_mpl
from __future__ import annotations

import numpy as np


def sequential_scanning_labeling(binary: np.ndarray,
                                 min_area: int = 100,
                                 rel_area_thresh: float = 0.0) -> tuple[np.ndarray, int]:
    """
    Двухпроходный алгоритм последовательного сканирования (4-связность).
    Оптимизирован через линейную индексацию памяти и отступ границ.
    """
    H, W = binary.shape
    W_pad = W + 1
    labels_flat = [0] * ((H + 1) * W_pad)
    parent = [0]

    xs, ys = np.nonzero(binary)
    if len(xs) == 0:
        return np.zeros((H, W), dtype=np.int32), 0

    flat_indices = (xs + 1) * W_pad + (ys + 1)
    current_label = 0

    # --- ПРОХОД 1: разметка и запись эквивалентностей ---
    for idx in flat_indices.tolist():
        b_label = labels_flat[idx - W_pad]  # сосед сверху (x - 1, y)
        c_label = labels_flat[idx - 1]      # сосед слева (x, y - 1)

        if b_label == 0 and c_label == 0:
            current_label += 1
            parent.append(current_label)
            labels_flat[idx] = current_label
        elif b_label != 0 and c_label == 0:
            labels_flat[idx] = b_label
        elif b_label == 0 and c_label != 0:
            labels_flat[idx] = c_label
        elif b_label == c_label:
            labels_flat[idx] = b_label
        else:
            ri = b_label
            while parent[ri] != ri:
                parent[ri] = parent[parent[ri]]
                ri = parent[ri]
            rj = c_label
            while parent[rj] != rj:
                parent[rj] = parent[parent[rj]]
                rj = parent[rj]

            if ri < rj:
                labels_flat[idx] = ri
                parent[rj] = ri
            else:
                labels_flat[idx] = rj
                parent[ri] = rj

    # --- ПРОХОД 2: сжатие дерева эквивалентностей и переразметка ---
    lut = np.zeros(current_label + 1, dtype=np.int32)
    for lbl in range(1, current_label + 1):
        r = lbl
        while parent[r] != r:
            r = parent[r]
        lut[lbl] = r

    labels_2d = np.array(labels_flat, dtype=np.int32).reshape((H + 1, W_pad))[1:, 1:]
    resolved_labels = lut[labels_2d]

    unique_roots, counts = np.unique(resolved_labels, return_counts=True)
    obj_counts = [cnt for rt, cnt in zip(unique_roots, counts) if rt != 0]
    max_obj_area = max(obj_counts) if obj_counts else 0
    effective_min_area = max(min_area, int(rel_area_thresh * max_obj_area))

    remap = np.zeros(current_label + 1, dtype=np.int32)
    new_id = 0
    for root, area in zip(unique_roots, counts):
        if root == 0 or area < effective_min_area:
            continue
        new_id += 1
        remap[root] = new_id

    return remap[resolved_labels], new_id


def get_object_bboxes(labels: np.ndarray, num_objects: int) -> dict[int, tuple[int, int, int, int]]:
    """Быстрое нахождение ограничивающих рамок (Bounding Box) для каждого объекта."""
    H, W = labels.shape
    ys, xs = np.nonzero(labels)
    lbls = labels[ys, xs]

    bboxes = {}
    for obj_id in range(1, num_objects + 1):
        m = (lbls == obj_id)
        if not np.any(m):
            continue
        obj_y = ys[m]
        obj_x = xs[m]
        y0 = max(0, int(obj_y.min()) - 1)
        y1 = min(H, int(obj_y.max()) + 2)
        x0 = max(0, int(obj_x.min()) - 1)
        x1 = min(W, int(obj_x.max()) + 2)
        bboxes[obj_id] = (y0, y1, x0, x1)
    return bboxes


def fill_holes_manual(labels: np.ndarray, num_objects: int) -> np.ndarray:
    """Заливка внутренних замкнутых полостей объектов внутри их локальных рамок."""
    filled_labels = labels.copy()
    bboxes = get_object_bboxes(labels, num_objects)

    for obj_id, (y0, y1, x0, x1) in bboxes.items():
        sub_obj = (labels[y0:y1, x0:x1] == obj_id)
        inv_bg = (~sub_obj).astype(np.uint8) * 255

        bg_labels, n_bg = sequential_scanning_labeling(inv_bg, min_area=1)
        border_labels = (set(np.unique(bg_labels[0, :])) |
                         set(np.unique(bg_labels[-1, :])) |
                         set(np.unique(bg_labels[:, 0])) |
                         set(np.unique(bg_labels[:, -1])))

        for bg_id in range(1, n_bg + 1):
            if bg_id not in border_labels:
                sub_obj[bg_labels == bg_id] = True

        filled_labels[y0:y1, x0:x1][sub_obj] = obj_id

    return filled_labels
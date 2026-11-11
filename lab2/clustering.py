from __future__ import annotations

import numpy as np


REFERENCE_CENTERS_RAW = np.array([
    [14.0, 1.50],  # Класс 1 ('8', '0' — компактные замкнутые)
    [34.0, 3.70],  # Класс 2 ('1' — сильно вытянутые)
    [54.0, 2.20],  # Класс 3 ('7', '3', 'птица' — сложные/изогнутые)
], dtype=np.float64)


def compute_mean_and_covariance_manual(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Формулы (2.9) и (2.10) из методички: вектор мат. ожиданий mu и ковариационная матрица Cov."""
    m, n = X.shape
    mu = np.zeros(n, dtype=np.float64)
    for i in range(n):
        mu[i] = np.sum(X[:, i]) / m

    cov = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i, n):
            d_ij = np.sum((X[:, i] - mu[i]) * (X[:, j] - mu[j])) / m
            cov[i, j] = d_ij
            cov[j, i] = d_ij

    return mu, cov


def k_medians_manual(X: np.ndarray,
                     k: int = 3,
                     init_centers: np.ndarray | None = None,
                     max_iter: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Ручная реализация алгоритма k-medians (Вариант 2, стр. 34–35 методички)."""
    m, n = X.shape

    if init_centers is not None and len(init_centers) == k:
        centers = init_centers.copy().astype(np.float64)
    elif m >= k:
        centers = np.zeros((k, n), dtype=np.float64)
        first_idx = int(np.argmin(X[:, 0]))
        centers[0] = X[first_idx]
        for c_idx in range(1, k):
            min_dists = np.full(m, np.inf)
            for prev_c in range(c_idx):
                d = np.sum(np.abs(X - centers[prev_c]), axis=1)
                min_dists = np.minimum(min_dists, d)
            next_idx = int(np.argmax(min_dists))
            centers[c_idx] = X[next_idx]
    else:
        raise ValueError("Для m < k необходимо передать начальные центры init_centers.")

    cluster_assignments = np.zeros(m, dtype=np.int32)

    for iteration in range(max_iter):
        old_assignments = cluster_assignments.copy()

        for i in range(m):
            best_cluster = 0
            best_dist = np.inf
            for j in range(k):
                dist = float(np.sum(np.abs(X[i] - centers[j])))
                if dist < best_dist:
                    best_dist = dist
                    best_cluster = j
            cluster_assignments[i] = best_cluster

        if iteration > 0 and np.array_equal(cluster_assignments, old_assignments):
            break

        if m < k:
            break

        for j in range(k):
            pts = X[cluster_assignments == j]
            if len(pts) > 0:
                for dim in range(n):
                    sorted_vals = np.sort(pts[:, dim])
                    mid = len(sorted_vals) // 2
                    if len(sorted_vals) % 2 == 1:
                        centers[j, dim] = sorted_vals[mid]
                    else:
                        centers[j, dim] = 0.5 * (sorted_vals[mid - 1] + sorted_vals[mid])

    return cluster_assignments, centers
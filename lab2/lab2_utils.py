from __future__ import annotations

import os
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg


def prepare_lab2_out_dir(image_path: str, output_root: str) -> str:
    """Создает индивидуальную папку под результат каждого изображения ('1', '2', ..., '11')."""
    norm_path = os.path.normpath(image_path)
    base_name = os.path.splitext(os.path.basename(norm_path))[0]
    parent_name = os.path.basename(os.path.dirname(norm_path))

    if base_name in ('12_no_bg', '13_mask', '01_original') and parent_name:
        folder_name = parent_name
    else:
        folder_name = base_name

    out_dir = os.path.join(output_root, folder_name)
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def save_fig_threadsafe(path: str, fig: Figure) -> None:
    """Потокобезопасное сохранение графика через FigureCanvasAgg (без глобального plt)."""
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    fig.clear()


def save_comparison_threadsafe(out_dir: str,
                               filename: str,
                               images: list[np.ndarray],
                               titles: list[str],
                               cmaps: list[str | None] | None = None,
                               figsize: tuple[int, int] = (14, 5)) -> None:
    """Потокобезопасная склейка и сохранение сравнительных изображений."""
    n = len(images)
    fig = Figure(figsize=figsize)
    for idx, (im, title) in enumerate(zip(images, titles)):
        ax = fig.add_subplot(1, n, idx + 1)
        cmap = cmaps[idx] if cmaps and cmaps[idx] else None
        ax.imshow(im, cmap=cmap)
        ax.set_title(title)
        ax.axis('off')
    fig.tight_layout()
    save_fig_threadsafe(os.path.join(out_dir, filename), fig)


def save_feature_space_plot(out_dir: str,
                            features: list[dict],
                            semantic_classes: np.ndarray,
                            color_map_mpl: dict[int, str]) -> None:
    """Потокобезопасное построение графика пространства признаков."""
    class_names = {
        0: 'Класс 1',
        1: 'Класс 2',
        2: 'Класс 3',
    }
    fig = Figure(figsize=(8, 6))
    ax = fig.add_subplot(111)
    plotted_labels = set()

    for feat, sem_cl in zip(features, semantic_classes):
        c_val = feat['compactness']
        e_val = feat['axis_ratio']
        sem_cl = int(sem_cl)
        lbl = class_names[sem_cl] if sem_cl not in plotted_labels else None
        plotted_labels.add(sem_cl)

        ax.scatter(c_val, e_val, s=140,
                   color=color_map_mpl[sem_cl], edgecolors='black', linewidth=1.5,
                   label=lbl)
        ax.annotate(f"ID {feat['id']}\n(C={c_val:.1f}, √E={e_val:.2f})", (c_val, e_val),
                    textcoords="offset points", xytext=(8, 5), fontsize=9)

    ax.set_title('Пространство инвариантных признаков (k-medians, k=3)')
    ax.set_xlabel('Компактность C = P² / A')
    ax.set_ylabel('Коэффициент удлиненности √E')
    ax.set_xlim(5, max(85.0, max(f['compactness'] for f in features) * 1.15))
    ax.set_ylim(0.8, 4.8)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(loc='upper right')
    save_fig_threadsafe(os.path.join(out_dir, '05_feature_space.png'), fig)
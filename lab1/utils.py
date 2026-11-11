from __future__ import annotations

import os
import numpy as np
import cv2
import matplotlib.pyplot as plt


# ---------- Сохранение графиков ----------

def save_fig(path, fig=None):
    """Сохраняет фигуру в файл и закрывает её."""
    if fig is None:
        fig = plt.gcf()
    fig.savefig(path, bbox_inches='tight', dpi=120)
    plt.close(fig)


def save_hist(path, title, xlabel, data, color,
              bins=256, range_=(0, 256), alpha=0.7):
    """Сохраняет гистограмму яркости в файл.
        bins : количество столбцов в гистограмме
        alpha : прозрачность столбцов
    """
    fig, ax = plt.subplots(figsize=(10, 4))
    # data.ravel() : разворачивание 2D массива в 1D
    ax.hist(data.ravel(), bins=bins, range=range_, color=color, alpha=alpha)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save_fig(path, fig)


def save_image(path, image):
    """Сохраняет uint8-изображение (серое или RGB)."""
    cv2.imwrite(path, image)


# ---------- Загрузка / подготовка ----------

def load_image(image_path):
    """Читает изображение, проверяет на None, возвращает (img_bgr, img_rgb, gray)."""
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Не удалось загрузить изображение: {image_path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return img_bgr, img_rgb, gray


def prepare_out_dir(image_path, output_root):
    """Создаёт <output_root>/<имя_файла_без_расширения>/ и возвращает путь."""
    img_name = os.path.splitext(os.path.basename(image_path))[0]
    out_dir = os.path.join(output_root, img_name)
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


# ---------- Стандартные «шапки» пайплайнов ----------

def save_original(out_dir, img_rgb, prefix='01'):
    """Сохраняет оригинал (RGB) как <prefix>_original.png."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(img_rgb)
    ax.set_title('Оригинал')
    ax.axis('off')
    save_fig(os.path.join(out_dir, f'{prefix}_original.png'), fig)


def save_gray(out_dir, gray, prefix='02'):
    """Сохраняет полутоновое изображение как <prefix>_gray.png."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(gray, cmap='gray')
    ax.set_title('Полутоновое изображение')
    ax.axis('off')
    save_fig(os.path.join(out_dir, f'{prefix}_gray.png'), fig)


def save_gray_hist(out_dir, gray, prefix='03'):
    """Сохраняет гистограмму серого как <prefix>_hist_gray.png."""
    save_hist(
        os.path.join(out_dir, f'{prefix}_hist_gray.png'),
        title='Гистограмма яркости (полутоновое)',
        xlabel='Яркость (0 - 255)',
        data=gray,
        color='steelblue',
    )


def save_comparison(out_dir, filename, images, titles, cmaps=None, figsize=None):
    """
    Универсальная сетка 1×N для сравнения изображений.

    Параметры:
        out_dir  : папка для сохранения
        filename : имя файла (например, '05_comparison.png')
        images   : список np.ndarray
        titles   : список подписей
        cmaps    : список cmap (None -> 'gray' для 2D, иначе RGB)
        figsize  : (w, h) на всю фигуру; если None — (6*n, 6)
    """
    n = len(images)
    if cmaps is None:
        cmaps = [None] * n
    if figsize is None:
        figsize = (6 * n, 6)

    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]

    for ax, img, title, cmap in zip(axes, images, titles, cmaps):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title)
        ax.axis('off')

    fig.tight_layout()
    save_fig(os.path.join(out_dir, filename), fig)


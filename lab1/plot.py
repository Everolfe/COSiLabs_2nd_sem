import matplotlib.pyplot as plt

def plot_hist(titles, xlabels, ravels, colors=None, bins=256, range_=(0, 256),
              alpha=0.7, figsize=(18, 4), grid_alpha=0.3):
    n = len(ravels)

    if colors is None:
        colors = [None] * n

    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]

    for ax, title, xlabel, data, color in zip(axes, titles, xlabels, ravels, colors):
        ax.hist(data.ravel(), bins=bins, range=range_, color=color, alpha=alpha)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.grid(alpha=grid_alpha)

    plt.tight_layout()
    plt.show()
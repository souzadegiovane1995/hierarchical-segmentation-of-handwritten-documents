"""Gráficos dos resultados: curvas de aprendizado e matrizes de confusão médias."""

import csv

import matplotlib

matplotlib.use("Agg")  # gera arquivos sem precisar de janela
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

TRAIN, VAL = "#257de0", "#f47230"
BEST, GRID, TEXT = "#9c9c9c", "#e5e5e5", "#191919"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
METRICS = [("dice_coef", "Dice"), ("iou", "IoU"), ("loss", "Loss")]


def read_history(path) -> dict[str, np.ndarray]:
    """Lê o history.csv gravado pelo CSVLogger."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}


def _style(ax):
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_curves(histories: dict, title: str, out_path) -> None:
    """histories: {seed: histórico}. Uma coluna por seed, uma linha por métrica."""
    seeds = sorted(histories)
    fig, axes = plt.subplots(len(METRICS), len(seeds), figsize=(4 * len(seeds), 8),
                             sharex="col", squeeze=False)
    for j, seed in enumerate(seeds):
        h = histories[seed]
        epochs = h["epoch"] + 1
        best = int(np.argmin(h["val_loss"])) + 1
        for i, (key, label) in enumerate(METRICS):
            ax = axes[i, j]
            ax.plot(epochs, h[key], color=TRAIN, linewidth=1.5, label="Treino")
            ax.plot(epochs, h[f"val_{key}"], color=VAL, linewidth=1.5, label="Validação")
            ax.axvline(best, color=BEST, linestyle="--", linewidth=1, label="Melhor época")
            _style(ax)
            if j == 0:
                ax.set_ylabel(label)
            if i == 0:
                ax.set_title(f"seed {seed} — melhor época {best}", fontsize=10)
        axes[-1, j].set_xlabel("Época")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion(mean: np.ndarray, std: np.ndarray, names: list[str], title: str, out_path) -> None:
    """Matriz de confusão média em %, com o desvio em cada célula."""
    n = len(names)
    fig, ax = plt.subplots(figsize=(1.4 * n + 2, 1.2 * n + 1.5))
    image = ax.imshow(mean, cmap=BLUES, vmin=0, vmax=100)
    for i in range(n):
        for j in range(n):
            color = "white" if mean[i, j] > 55 else TEXT
            ax.text(j, i, f"{mean[i, j]:.1f}%\n±{std[i, j]:.1f}",
                    ha="center", va="center", fontsize=9, color=color)
    ax.set_xticks(range(n), names)
    ax.set_yticks(range(n), names)
    ax.set_xlabel("Classe prevista")
    ax.set_ylabel("Classe real")
    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(image, ax=ax, fraction=0.046, label="% dos pixels da classe real")
    ax.set_title(title, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
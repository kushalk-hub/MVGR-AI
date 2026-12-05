"""Training curves and confusion-matrix figures (matplotlib, CPU-only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_curves(history: dict[str, Any], output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, history["train_loss"], marker="o", label="train loss")
    axes[0].plot(epochs, history["val_loss"], marker="o", label="validation loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss (BCEWithLogits)")
    axes[0].legend()
    axes[0].set_title("Loss curves")
    axes[1].plot(epochs, history["val_f1_macro"], marker="o", color="green")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("macro-F1")
    axes[1].set_title("Validation macro-F1")
    fig.tight_layout()
    fig.savefig(output_path, dpi=110)
    plt.close(fig)
    return output_path


def plot_confusion_matrix(
    matrix: list[list[int]],
    class_names: list[str],
    output_path: str | Path,
    title: str,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(matrix)
    fig, axis = plt.subplots(figsize=(4.5, 4))
    image = axis.imshow(values, cmap="Blues")
    axis.set_xticks([0, 1], class_names, rotation=30, ha="right")
    axis.set_yticks([0, 1], class_names)
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    axis.set_title(title)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            axis.text(column, row, str(int(values[row, column])), ha="center", va="center",
                      color="white" if values[row, column] > values.max() / 2 else "black")
    fig.colorbar(image, ax=axis, fraction=0.046)
    fig.tight_layout()
    fig.savefig(output_path, dpi=110)
    plt.close(fig)
    return output_path

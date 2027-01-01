"""
Wykresy z oceny modelu, zapisywane w results/. Wywołuje je src/evaluate.py.

learning_curves  strata i macro-F1 w kolejnych epokach dla trzech strategii
group_matrix     macierz pomyłek dla 43 grup ogólnych, w procentach wiersza;
                 dla 81 klas byłaby nieczytelna
worst_images     zdjęcia z tabeli najgorszych błędów
"""

import csv

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix

from src.config import DATA_DIR, RESULTS_DIR, STRATEGIES

COLORS = {"frozen": "#e08a00", "finetune": "#1f7a3d", "scratch": "#777777"}


def learning_curves(runs: dict) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for strategy, run in runs.items():
        with open(RESULTS_DIR / "history" / f"{run['name']}.csv", newline="", encoding="utf-8") as handle:
            rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(handle)]
        epochs = [row["epoch"] for row in rows]
        axes[0].plot(epochs, [row["train_loss"] for row in rows], "--", color=COLORS[strategy])
        axes[0].plot(epochs, [row["val_loss"] for row in rows], color=COLORS[strategy], label=STRATEGIES[strategy])
        axes[1].plot(epochs, [row["val_macro_f1"] for row in rows], color=COLORS[strategy], label=STRATEGIES[strategy])
    axes[0].set_title("strata: linia ciągła walidacja, przerywana uczenie")
    axes[1].set_title("macro-F1 na walidacji")
    for axis in axes:
        axis.set_xlabel("epoka")
        axis.grid(alpha=0.3)
        axis.legend()
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "learning_curves.png", dpi=150)
    plt.close(figure)


def group_matrix(labels: np.ndarray, predicted: np.ndarray, names: list[str]) -> None:
    matrix = confusion_matrix(labels, predicted, normalize="true") * 100
    figure, axis = plt.subplots(figsize=(13, 12))
    axis.imshow(matrix, cmap="Greens", vmin=0, vmax=100)
    axis.set_xticks(range(len(names)), names, rotation=90, fontsize=8)
    axis.set_yticks(range(len(names)), names, fontsize=8)
    axis.set_xlabel("przewidziana grupa")
    axis.set_ylabel("prawdziwa grupa")
    for row, column in zip(*np.where(matrix >= 5)):
        color = "white" if matrix[row, column] > 55 else "black"
        axis.text(column, row, f"{matrix[row, column]:.0f}", ha="center", va="center", fontsize=6, color=color)
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "confusion_groups.png", dpi=150)
    plt.close(figure)


def worst_images(table: list[dict]) -> None:
    figure, axes = plt.subplots(2, 5, figsize=(16, 7.4))
    for axis, row in zip(axes.flat, table):
        with Image.open(DATA_DIR / row["path"]) as image:
            axis.imshow(image.convert("RGB"))
        axis.set_title(f"jest: {row['true']}\nmodel: {row['predicted']} ({row['confidence']:.0%})", fontsize=9)
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "worst_examples.png", dpi=130)
    plt.close(figure)

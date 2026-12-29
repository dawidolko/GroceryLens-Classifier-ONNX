"""
Metryki wspólne dla wszystkich etapów projektu.

scores        accuracy, macro-F1 i top-5 z logitów (albo wyników SVM)
softmax       logity -> prawdopodobieństwa
save_table    zapis tabeli wyników do results/<nazwa>.csv

Macro-F1 to średnia F1 po klasach, więc mała klasa liczy się tak samo jak duża.
"""

import csv

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score

from src.config import NUM_CLASSES, RESULTS_DIR


def scores(logits: np.ndarray, labels: np.ndarray) -> dict:
    predicted = logits.argmax(1)
    return {
        "accuracy": round(float(accuracy_score(labels, predicted)), 4),
        "macro_f1": round(float(f1_score(labels, predicted, average="macro", zero_division=0)), 4),
        "top5": round(float(top_k_accuracy_score(labels, logits, k=5, labels=range(NUM_CLASSES))), 4),
    }


def softmax(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def save_table(name: str, rows: list[dict]) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / f"{name}.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

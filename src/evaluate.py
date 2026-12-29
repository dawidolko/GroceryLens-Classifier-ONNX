"""
Ocena modeli na oficjalnym zbiorze testowym. Uruchamiana raz, po wybraniu modeli.

best_run            dla każdej strategii bierze uruchomienie z najwyższym macro-F1
                    na walidacji (results/experiments.csv); test nie bierze udziału w wyborze
interval            95% przedział ufności metryki: 1000 razy losujemy ze zwracaniem
                    tyle samo zdjęć testowych i liczymy metrykę od nowa (bootstrap)
threshold_from_val  pierwszy sposób wyboru progu "unknown": na zwykłej walidacji
                    odrzucamy najwyżej 5% dobrze rozpoznanych zdjęć
threshold_effect    co próg robi na teście: ile zdjęć zostaje, ile błędów łapie;
                    liczymy to też dla progu z src/crossval.py, którego używa API
group_matrix        macierz pomyłek dla 43 grup ogólnych, w procentach wiersza
confused_pairs      najczęściej mylone pary klas
worst_examples      10 błędów, przy których model był najbardziej pewny siebie

Najlepszy model trafia do models/resnet18_best.pt, tabele i wykresy do results/,
a próg i metryki do results/summary.json.

Przed uruchomieniem: src/train.py dla trzech strategii i src/crossval.py --folds scene.
Użycie: python -m src.evaluate
"""

import csv
import json
import shutil

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.config import DATA_DIR, MODELS_DIR, NUM_CLASSES, RESULTS_DIR, SEED
from src.images import class_names, eval_transform, make_loader, open_split, read_split
from src.metrics import save_table, scores, softmax
from src.model import load_model, predict

STRATEGIES = {"frozen": "zamrożony szkielet", "finetune": "fine-tuning", "scratch": "bez pretrenowania"}
MAX_REJECTED = 0.05


def best_run(strategy: str) -> dict:
    with open(RESULTS_DIR / "experiments.csv", newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["strategy"] == strategy]
    return max(rows, key=lambda row: float(row["val_macro_f1"]))


def groups() -> tuple[np.ndarray, list[str]]:
    with open(DATA_DIR / "classes.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))[1:]
    coarse = np.zeros(NUM_CLASSES, dtype=int)
    names = {}
    for row in rows:
        coarse[int(row[1])] = int(row[3])
        names[int(row[3])] = row[2]
    return coarse, [names[index] for index in range(len(names))]


def interval(labels: np.ndarray, predicted: np.ndarray, metric) -> list[float]:
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(1000):
        chosen = rng.integers(0, len(labels), len(labels))
        values.append(metric(labels[chosen], predicted[chosen]))
    return [round(float(value), 4) for value in np.percentile(values, [2.5, 97.5])]


def macro_f1(labels: np.ndarray, predicted: np.ndarray) -> float:
    return f1_score(labels, predicted, average="macro", zero_division=0)


def threshold_from_val(probabilities: np.ndarray, labels: np.ndarray) -> float:
    correct = probabilities.argmax(1) == labels
    confidence = probabilities.max(1)[correct]
    return round(float(np.floor(np.quantile(confidence, MAX_REJECTED) * 100)) / 100, 2)


def threshold_effect(probabilities: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    correct = probabilities.argmax(1) == labels
    accepted = probabilities.max(1) >= threshold
    return {
        "threshold": threshold,
        "accepted_share": round(float(accepted.mean()), 4),
        "accuracy_of_accepted": round(float(correct[accepted].mean()), 4),
        "caught_errors_share": round(float((~accepted[~correct]).mean()), 4),
        "rejected_correct_share": round(float((~accepted[correct]).mean()), 4),
    }


def group_matrix(labels: np.ndarray, predicted: np.ndarray) -> float:
    coarse, names = groups()
    matrix = confusion_matrix(coarse[labels], coarse[predicted], normalize="true") * 100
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
    return round(float((coarse[labels] == coarse[predicted]).mean()), 4)


def confused_pairs(labels: np.ndarray, predicted: np.ndarray, count: int = 10) -> list[dict]:
    names = class_names()
    matrix = confusion_matrix(labels, predicted, labels=range(NUM_CLASSES))
    totals = matrix.sum(1)
    np.fill_diagonal(matrix, 0)
    order = np.argsort(matrix, axis=None)[::-1][:count]
    return [
        {"true": names[row], "predicted": names[column], "count": int(matrix[row, column]),
         "of": int(totals[row])}
        for row, column in zip(*np.unravel_index(order, matrix.shape))
    ]


def class_table(labels: np.ndarray, predicted: np.ndarray) -> list[dict]:
    names = class_names()
    values = f1_score(labels, predicted, average=None, labels=range(NUM_CLASSES), zero_division=0)
    train = np.bincount([label for _, label in read_split("train")], minlength=NUM_CLASSES)
    test = np.bincount(labels, minlength=NUM_CLASSES)
    rows = [{"class": names[i], "f1": round(float(values[i]), 3), "train": int(train[i]), "test": int(test[i])}
            for i in range(NUM_CLASSES)]
    return sorted(rows, key=lambda row: row["f1"])


def worst_examples(probabilities: np.ndarray, labels: np.ndarray, count: int = 10) -> list[dict]:
    names, rows = class_names(), read_split("test")
    predicted = probabilities.argmax(1)
    wrong = np.where(predicted != labels)[0]
    worst = wrong[np.argsort(probabilities[wrong, predicted[wrong]])[::-1][:count]]
    table = [
        {"path": rows[i][0], "true": names[labels[i]], "predicted": names[predicted[i]],
         "confidence": round(float(probabilities[i, predicted[i]]), 3),
         "true_probability": round(float(probabilities[i, labels[i]]), 3)}
        for i in worst
    ]
    figure, axes = plt.subplots(2, 5, figsize=(16, 7.4))
    for axis, row in zip(axes.flat, table):
        with Image.open(DATA_DIR / row["path"]) as image:
            axis.imshow(image.convert("RGB"))
        axis.set_title(f"jest: {row['true']}\nmodel: {row['predicted']} ({row['confidence']:.0%})", fontsize=9)
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "worst_examples.png", dpi=130)
    plt.close(figure)
    return table


def learning_curves(runs: dict) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    colors = {"frozen": "#e08a00", "finetune": "#1f7a3d", "scratch": "#777777"}
    for strategy, run in runs.items():
        with open(RESULTS_DIR / "history" / f"{run['name']}.csv", newline="", encoding="utf-8") as handle:
            rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(handle)]
        epochs = [row["epoch"] for row in rows]
        axes[0].plot(epochs, [row["train_loss"] for row in rows], "--", color=colors[strategy])
        axes[0].plot(epochs, [row["val_loss"] for row in rows], color=colors[strategy], label=STRATEGIES[strategy])
        axes[1].plot(epochs, [row["val_macro_f1"] for row in rows], color=colors[strategy], label=STRATEGIES[strategy])
    axes[0].set_title("strata: ciągła val, przerywana train")
    axes[1].set_title("macro-F1 na walidacji")
    for axis in axes:
        axis.set_xlabel("epoka")
        axis.grid(alpha=0.3)
        axis.legend()
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "learning_curves.png", dpi=150)
    plt.close(figure)


def main() -> None:
    test = make_loader(open_split("test", eval_transform))
    val = make_loader(open_split("val", eval_transform))
    runs = {strategy: best_run(strategy) for strategy in STRATEGIES}
    learning_curves(runs)

    table, outputs = [], {}
    for strategy, run in runs.items():
        outputs[strategy], labels = predict(load_model(run["name"]), test, "cpu")
        table.append({"model": STRATEGIES[strategy], "run": run["name"],
                      "val_macro_f1": float(run["val_macro_f1"]), **scores(outputs[strategy], labels)})
        print(table[-1])
    save_table("strategies", table)

    winner = max(runs, key=lambda strategy: float(runs[strategy]["val_macro_f1"]))
    shutil.copy(MODELS_DIR / f"{runs[winner]['name']}.pt", MODELS_DIR / "resnet18_best.pt")
    val_logits, val_labels = predict(load_model("resnet18_best"), val, "cpu")
    crossval = json.loads((RESULTS_DIR / "crossval.json").read_text(encoding="utf-8"))
    thresholds = {"walidacja": threshold_from_val(softmax(val_logits), val_labels),
                  "sceny": crossval["scene"]["threshold"]}

    probabilities = softmax(outputs[winner])
    predicted = probabilities.argmax(1)
    save_table("classes", class_table(labels, predicted))
    save_table("confused_pairs", confused_pairs(labels, predicted))
    save_table("worst_examples", worst_examples(probabilities, labels))
    effects = [{"source": name, **threshold_effect(probabilities, labels, value)} for name, value in thresholds.items()]
    save_table("thresholds", effects)
    summary = {
        "run": runs[winner]["name"],
        "strategy": winner,
        "test": scores(outputs[winner], labels),
        "accuracy_interval": interval(labels, predicted, accuracy_score),
        "macro_f1_interval": interval(labels, predicted, macro_f1),
        "group_accuracy": group_matrix(labels, predicted),
        "unknown": effects[1],
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

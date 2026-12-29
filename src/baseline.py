"""
Baseline'y, czyli wyniki, które model po uczeniu powinien pobić.

majority    zawsze zwraca klasę, która ma najwięcej zdjęć w train
features    512 liczb z przedostatniej warstwy ResNet-18 z wagami ImageNet,
            bez żadnego uczenia sieci na naszych zdjęciach
svm         liniowy SVM na tych cechach; stałą C wybieramy na walidacji

Trzeci baseline, ResNet-18 uczony od zera, tworzy src/train.py --strategy scratch.
Wynik: results/baselines.csv.

Użycie: python -m src.baseline
"""

import numpy as np
import torch.nn as nn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from torchvision import models

from src.config import NUM_CLASSES, SEED
from src.images import eval_transform, make_loader, open_split
from src.metrics import save_table, scores
from src.model import device, predict

C_VALUES = [0.0001, 0.001, 0.01, 0.1]


def majority(train_labels: np.ndarray, count: int) -> np.ndarray:
    logits = np.zeros((count, NUM_CLASSES))
    logits[:, np.bincount(train_labels).argmax()] = 1.0
    return logits


def features(name: str) -> tuple[np.ndarray, np.ndarray]:
    model = models.resnet18(weights="IMAGENET1K_V1")
    model.fc = nn.Identity()
    where = device()
    return predict(model.to(where), make_loader(open_split(name, eval_transform)), where)


def svm(train_x, train_y, val_x, val_y):
    best_f1, best_model = -1.0, None
    for c in C_VALUES:
        model = make_pipeline(StandardScaler(), LinearSVC(C=c, random_state=SEED))
        model.fit(train_x, train_y)
        result = scores(model.decision_function(val_x), val_y)
        print(f"SVM C={c:g}  val: {result}")
        if result["macro_f1"] > best_f1:
            best_f1, best_model = result["macro_f1"], model
    return best_model


def main() -> None:
    train_x, train_y = features("train")
    val_x, val_y = features("val")
    test_x, test_y = features("test")
    model = svm(train_x, train_y, val_x, val_y)
    rows = [
        {"model": "klasa większościowa", **scores(majority(train_y, len(test_y)), test_y)},
        {"model": "cechy ImageNet + SVM", **scores(model.decision_function(test_x), test_y)},
    ]
    save_table("baselines", rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()

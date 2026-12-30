"""
Walidacja krzyżowa: 5 modeli, każde zdjęcie z train i val oceniane przez model, który go nie widział.

Zwykła walidacja pochodzi z tych samych sklepów co uczenie, więc jej wynik jest zawyżony.
Dlatego dzielimy zdjęcia na 5 części tak, żeby cała scena trafiła do jednej z nich:

scene_folds       w każdej klasie KMeans dzieli zdjęcia na 5 grup podobnych do siebie
                  (cechy ResNet-18 z ImageNet: ta sama skrzynka, półka i światło), a każda
                  grupa trafia do innej części; model ocenia więc produkt w scenie, której
                  nie widział, tak jak w nowym sklepie
pick              wybiera zdjęcia o podanych numerach
train_fold        uczy jeden model z ustawieniami najlepszego fine-tuningu; bierzemy wagi
                  z ostatniej epoki, żeby oceniana część nie wpływała na wybór
choose_threshold  próg "unknown" z tych predykcji: największa różnica między odsetkiem
                  przyjętych dobrych i przyjętych złych odpowiedzi (indeks Youdena)

Wynik: results/crossval_scene.csv z predykcją każdego zdjęcia i results/crossval.json.

Użycie: python -m src.crossval
"""

import json

import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score, roc_curve
from torch.optim import SGD
from torch.optim.lr_scheduler import StepLR
from torchvision import models

from src.config import NUM_CLASSES, RESULTS_DIR, SEED
from src.images import GroceryImages, eval_transform, load_images, make_loader, read_split, train_transform
from src.metrics import save_table, softmax
from src.model import build_model, device, predict
from src.train import train_epoch

FOLDS = 5
LR, EPOCHS, STEP = 0.01, 20, 7


def scene_folds(rows: list, images: list) -> np.ndarray:
    model = models.resnet18(weights="IMAGENET1K_V1")
    model.fc = nn.Identity()
    where = device()
    features, labels = predict(model.to(where), make_loader(GroceryImages(rows, images, eval_transform)), where)
    folds = np.zeros(len(rows), dtype=int)
    for label in range(NUM_CLASSES):
        members = np.where(labels == label)[0]
        folds[members] = KMeans(FOLDS, n_init=10, random_state=SEED).fit_predict(features[members])
    return folds


def pick(rows: list, images: list, chosen: np.ndarray, transform) -> GroceryImages:
    return GroceryImages([rows[i] for i in chosen], [images[i] for i in chosen], transform)


def train_fold(train: GroceryImages, held_out: GroceryImages, where: str) -> np.ndarray:
    torch.manual_seed(SEED)
    model = build_model("finetune").to(where)
    optimizer = SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=STEP, gamma=0.1)
    loader = make_loader(train, shuffle=True)
    for _ in range(EPOCHS):
        train_epoch(model, loader, nn.CrossEntropyLoss(), optimizer, where, "finetune")
        scheduler.step()
    return softmax(predict(model, make_loader(held_out), where)[0])


def choose_threshold(confidence: np.ndarray, correct: np.ndarray) -> float:
    wrong_accepted, right_accepted, thresholds = roc_curve(correct, confidence)
    best = np.argmax(right_accepted - wrong_accepted)
    return round(float(thresholds[best]), 2)


def main() -> None:
    where = device()
    rows = read_split("train") + read_split("val")
    images = load_images(rows)
    labels = np.array([label for _, label in rows])
    folds = scene_folds(rows, images)
    probabilities = np.zeros((len(rows), NUM_CLASSES))
    accuracy, macro_f1 = [], []
    for fold in range(FOLDS):
        inside, outside = np.where(folds != fold)[0], np.where(folds == fold)[0]
        probabilities[outside] = train_fold(pick(rows, images, inside, train_transform),
                                            pick(rows, images, outside, eval_transform), where)
        predicted = probabilities[outside].argmax(1)
        accuracy.append(float(accuracy_score(labels[outside], predicted)))
        macro_f1.append(float(f1_score(labels[outside], predicted, average="macro", zero_division=0)))
        print(f"część {fold + 1}: {len(outside)} zdjęć, accuracy {accuracy[-1]:.3f}, macro-F1 {macro_f1[-1]:.3f}", flush=True)

    predicted, confidence = probabilities.argmax(1), probabilities.max(1)
    save_table("crossval_scene", [
        {"path": rows[i][0], "fold": int(folds[i]) + 1, "true": int(labels[i]), "predicted": int(predicted[i]),
         "confidence": round(float(confidence[i]), 4)} for i in range(len(rows))])
    result = {
        "accuracy": [round(value, 4) for value in accuracy],
        "accuracy_mean": round(float(np.mean(accuracy)), 4), "accuracy_std": round(float(np.std(accuracy)), 4),
        "macro_f1_mean": round(float(np.mean(macro_f1)), 4), "macro_f1_std": round(float(np.std(macro_f1)), 4),
        "threshold": choose_threshold(confidence, predicted == labels),
    }
    (RESULTS_DIR / "crossval.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

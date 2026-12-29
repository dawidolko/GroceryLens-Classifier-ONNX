"""
Walidacja krzyżowa: 5 modeli, każde zdjęcie z train i val oceniane przez model, który go nie widział.

Zwykła walidacja pochodzi z tych samych sklepów co uczenie, więc jej wynik jest zawyżony.
Dlatego dzielimy zdjęcia na 5 części na dwa sposoby i porównujemy wyniki:

similar_folds   razem trzymamy tylko prawie identyczne zdjęcia (jak w src/data.py)
scene_folds     razem trzymamy całe sceny: w każdej klasie KMeans dzieli zdjęcia na 5
                grup podobnych do siebie (cechy ResNet-18 z ImageNet: ta sama skrzynka,
                półka i światło), a każda grupa trafia do innej części; model ocenia więc
                produkt w scenie, której nie widział, tak jak w nowym sklepie
train_fold      uczy jeden model z ustawieniami najlepszego fine-tuningu; bierzemy wagi
                z ostatniej epoki, żeby oceniana część nie wpływała na wybór
choose_threshold  próg "unknown" z predykcji dla scen: największa różnica między
                odsetkiem przyjętych dobrych i przyjętych złych odpowiedzi (indeks Youdena)

Wynik: results/crossval_<sposób>.csv z predykcją każdego zdjęcia i results/crossval.json.

Użycie: python -m src.crossval --folds scene
"""

import argparse
import json

import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from torch.optim import SGD
from torch.optim.lr_scheduler import StepLR
from torchvision import models

from src.config import HASH_DISTANCE, NUM_CLASSES, RESULTS_DIR, SEED
from src.data import group_similar
from src.images import GroceryImages, eval_transform, load_images, make_loader, read_split, train_transform
from src.metrics import save_table, softmax
from src.model import build_model, device, predict
from src.train import train_epoch

FOLDS = 5
LR, EPOCHS, STEP = 0.01, 20, 7


def similar_folds(rows: list, images: list) -> np.ndarray:
    labels = np.array([label for _, label in rows])
    position = {path: index for index, (path, _) in enumerate(rows)}
    groups = np.zeros(len(rows), dtype=int)
    number = 0
    for label in range(NUM_CLASSES):
        for group in group_similar([(path, fine, 0) for path, fine in rows if fine == label], HASH_DISTANCE):
            groups[[position[path] for path, _, _ in group]] = number
            number += 1
    folds = np.zeros(len(rows), dtype=int)
    splitter = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=SEED)
    for fold, (_, held_out) in enumerate(splitter.split(labels, labels, groups)):
        folds[held_out] = fold
    return folds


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", choices=["similar", "scene"], required=True)
    args = parser.parse_args()

    where = device()
    rows = read_split("train") + read_split("val")
    images = load_images(rows)
    labels = np.array([label for _, label in rows])
    folds = {"similar": similar_folds, "scene": scene_folds}[args.folds](rows, images)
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
    save_table(f"crossval_{args.folds}", [
        {"path": rows[i][0], "fold": int(folds[i]) + 1, "true": int(labels[i]), "predicted": int(predicted[i]),
         "confidence": round(float(confidence[i]), 4)} for i in range(len(rows))])
    path = RESULTS_DIR / "crossval.json"
    results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    results[args.folds] = {
        "accuracy": [round(value, 4) for value in accuracy],
        "accuracy_mean": round(float(np.mean(accuracy)), 4), "accuracy_std": round(float(np.std(accuracy)), 4),
        "macro_f1_mean": round(float(np.mean(macro_f1)), 4), "macro_f1_std": round(float(np.std(macro_f1)), 4),
        "threshold": choose_threshold(confidence, predicted == labels),
    }
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results[args.folds], indent=2))


if __name__ == "__main__":
    main()

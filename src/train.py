"""
Uczenie jednego modelu według funkcji train_model z laboratorium 9.

train_epoch     jedno przejście przez zbiór treningowy; zwraca średnią stratę i accuracy
validate        strata, accuracy i macro-F1 na walidacji
train_model     pętla po epokach; zapamiętuje wagi z epoki o najwyższym macro-F1
                na walidacji, bo to jest główna metryka projektu
save_history    krzywe uczenia w results/history/<nazwa>.csv
log_run         dopisuje uruchomienie do results/experiments.csv, także słabe

W strategii frozen cała sieć zostaje w trybie eval, żeby warstwy BatchNorm
nie zmieniały średnich policzonych na ImageNet. Learning rate maleje 10 razy
co step epok (StepLR). Zbioru testowego ten plik nie używa.

Użycie: python -m src.train --strategy finetune --lr 0.005
"""

import argparse
import copy
import csv
import time
from datetime import date

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import SGD
from torch.optim.lr_scheduler import StepLR

from src.config import BATCH_SIZE, MODELS_DIR, RESULTS_DIR, SEED
from src.images import eval_transform, make_loader, open_split, train_transform
from src.model import build_model, device, predict


def train_epoch(model, loader, criterion, optimizer, where, strategy):
    model.train(mode=strategy != "frozen")
    total_loss, correct, seen = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(where), labels.to(where)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
        correct += (outputs.argmax(1) == labels).sum().item()
        seen += len(labels)
    return total_loss / seen, correct / seen


def validate(model, loader, criterion, where):
    logits, labels = predict(model, loader, where)
    loss = criterion(torch.from_numpy(logits), torch.from_numpy(labels)).item()
    predicted = logits.argmax(1)
    return loss, accuracy_score(labels, predicted), f1_score(labels, predicted, average="macro")


def train_model(model, loaders, strategy, lr, epochs, step, where):
    criterion = nn.CrossEntropyLoss()
    learned = [param for param in model.parameters() if param.requires_grad]
    optimizer = SGD(learned, lr=lr, momentum=0.9, weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=step, gamma=0.1)
    history, best_f1, best_state = [], -1.0, None
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_epoch(model, loaders["train"], criterion, optimizer, where, strategy)
        val_loss, val_acc, val_f1 = validate(model, loaders["val"], criterion, where)
        scheduler.step()
        history.append([epoch, train_loss, train_acc, val_loss, val_acc, val_f1])
        print(f"epoka {epoch:>2}  train: strata {train_loss:.3f} acc {train_acc:.3f}"
              f"  val: strata {val_loss:.3f} acc {val_acc:.3f} macro-F1 {val_f1:.3f}", flush=True)
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return history


def save_history(history, name):
    folder = RESULTS_DIR / "history"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{name}.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_macro_f1"])
        writer.writerows([row[0]] + [round(value, 4) for value in row[1:]] for row in history)


def log_run(name, args, history, seconds, where):
    path = RESULTS_DIR / "experiments.csv"
    is_new = not path.exists()
    best = max(history, key=lambda row: row[5])
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        if is_new:
            writer.writerow(["date", "name", "strategy", "lr", "epochs", "step", "batch", "best_epoch",
                             "val_acc", "val_macro_f1", "seconds", "device"])
        writer.writerow([date.today(), name, args.strategy, args.lr, args.epochs, args.step, BATCH_SIZE,
                         best[0], round(best[4], 4), round(best[5], 4), round(seconds), where])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", choices=["frozen", "finetune", "scratch"], required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--step", type=int, default=7)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    where = device()
    name = f"{args.strategy}_lr{args.lr:g}"
    loaders = {
        "train": make_loader(open_split("train", train_transform), shuffle=True),
        "val": make_loader(open_split("val", eval_transform)),
    }
    model = build_model(args.strategy).to(where)
    print(f"{name} na {where}")
    start = time.time()
    history = train_model(model, loaders, args.strategy, args.lr, args.epochs, args.step, where)
    seconds = time.time() - start

    MODELS_DIR.mkdir(exist_ok=True)
    torch.save({key: value.cpu() for key, value in model.state_dict().items()}, MODELS_DIR / f"{name}.pt")
    save_history(history, name)
    log_run(name, args, history, seconds, where)
    print(f"Najlepsze macro-F1 na walidacji: {max(row[5] for row in history):.4f}, czas {seconds:.0f} s")


if __name__ == "__main__":
    main()

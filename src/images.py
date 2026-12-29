"""
Zdjęcia dla PyTorch: wczytanie podziału z CSV, transformacje i DataLoader.

read_split      lista (ścieżka, id klasy) z data/splits
class_names     81 nazw klas w kolejności id, z pliku classes.csv zbioru
train_transform losowy wycinek i losowe odbicie: za każdym razem model widzi
                trochę inne zdjęcie, więc trudniej mu nauczyć się go na pamięć
eval_transform  zawsze ten sam środkowy kwadrat; tak samo liczy api/preprocess.py
load_images     wczytuje zdjęcia raz i trzyma je w pamięci już zmniejszone,
                bo czytanie z dysku w każdej epoce trwa dłużej
GroceryImages   Dataset: zdjęcie po transformacji i numer klasy
open_split      gotowy Dataset dla train, val albo test
make_loader     DataLoader; w uczeniu kolejność jest losowa, ale zależna od ziarna
"""

import csv

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import BATCH_SIZE, CROP, DATA_DIR, MEAN, RESIZE, SEED, SPLITS_DIR, STD

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(CROP, scale=(0.5, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

eval_transform = transforms.Compose([
    transforms.CenterCrop(CROP),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def read_split(name: str) -> list[tuple[str, int]]:
    with open(SPLITS_DIR / f"{name}.csv", newline="", encoding="utf-8") as handle:
        return [(row["path"], int(row["fine"])) for row in csv.DictReader(handle)]


def class_names() -> list[str]:
    with open(DATA_DIR / "classes.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))[1:]
    names = {int(row[1]): row[0] for row in rows}
    return [names[index] for index in range(len(names))]


def load_images(rows: list[tuple[str, int]]) -> list[Image.Image]:
    resize = transforms.Resize(RESIZE)
    images = []
    for path, _ in rows:
        with Image.open(DATA_DIR / path) as image:
            images.append(resize(image.convert("RGB")))
    return images


class GroceryImages(Dataset):
    def __init__(self, rows: list[tuple[str, int]], images: list[Image.Image], transform):
        self.rows = rows
        self.images = images
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        return self.transform(self.images[index]), self.rows[index][1]


def open_split(name: str, transform) -> GroceryImages:
    rows = read_split(name)
    return GroceryImages(rows, load_images(rows), transform)


def make_loader(dataset: Dataset, shuffle: bool = False) -> DataLoader:
    generator = torch.Generator().manual_seed(SEED)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, generator=generator)

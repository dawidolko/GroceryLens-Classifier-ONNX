"""
Podział danych na train, val i test.

Oficjalny zbiór testowy zostaje bez zmian. Oficjalne train i val łączymy
i dzielimy sami 85/15 osobno w każdej klasie, bo oficjalny val obejmuje tylko
60 z 81 klas. Prawie identyczne zdjęcia trafiają zawsze do tej samej części,
inaczej model widziałby w walidacji zdjęcia, które zna z uczenia.

read_list        czyta oficjalną listę: ścieżka, id klasy, id grupy ogólnej
image_hash       skrót zdjęcia (dHash): zdjęcie w odcieniach szarości zmniejszamy
                 do 9 x 8 pikseli i dla każdej pary sąsiadów w wierszu zapisujemy,
                 czy prawy piksel jest jaśniejszy od lewego; wychodzą 64 bity
hash_distances   macierz liczby różnych bitów między wszystkimi parami skrótów
group_similar    łączy zdjęcia jednej klasy w grupy: dwa zdjęcia są w jednej grupie,
                 gdy ich skróty różnią się najwyżej o max_distance bitów, także
                 pośrednio (A podobne do B, B podobne do C)
split_class      losuje kolejność grup i dokłada całe grupy do walidacji, dopóki
                 mieszczą się w limicie val_share
make_splits      robi podział dla wszystkich klas
save_split       zapisuje listę zdjęć do CSV

Użycie: python -m src.data
"""

import csv
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import DATA_DIR, HASH_DISTANCE, HASH_SIZE, SEED, SPLITS_DIR, VAL_SHARE

Row = tuple[str, int, int]


def read_list(name: str) -> list[Row]:
    rows = []
    for line in (DATA_DIR / f"{name}.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            path, fine, coarse = (part.strip() for part in line.split(","))
            rows.append((path, int(fine), int(coarse)))
    return rows


def image_hash(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        small = image.convert("L").resize((HASH_SIZE + 1, HASH_SIZE), Image.BILINEAR)
    pixels = np.asarray(small, dtype=np.int16)
    return (pixels[:, 1:] > pixels[:, :-1]).ravel()


def hash_distances(hashes: list[np.ndarray]) -> np.ndarray:
    bits = np.array(hashes, dtype=np.int16)
    only_first = bits @ (1 - bits).T
    return only_first + only_first.T


def group_similar(rows: list[Row], max_distance: int) -> list[list[Row]]:
    distances = hash_distances([image_hash(DATA_DIR / path) for path, _, _ in rows])
    waiting = set(range(len(rows)))
    groups = []
    while waiting:
        to_check = [min(waiting)]
        waiting.remove(to_check[0])
        group = []
        while to_check:
            current = to_check.pop()
            group.append(current)
            similar = [other for other in waiting if distances[current, other] <= max_distance]
            waiting.difference_update(similar)
            to_check.extend(similar)
        groups.append([rows[index] for index in sorted(group)])
    return groups


def split_class(
    groups: list[list[Row]], val_share: float, rng: random.Random
) -> tuple[list[Row], list[Row]]:
    limit = round(val_share * sum(len(group) for group in groups))
    shuffled = groups.copy()
    rng.shuffle(shuffled)
    train, val = [], []
    for group in shuffled:
        if len(val) + len(group) <= limit:
            val.extend(group)
        else:
            train.extend(group)
    return train, val


def make_splits() -> dict[str, list[Row]]:
    by_class = defaultdict(list)
    for row in read_list("train") + read_list("val"):
        by_class[row[1]].append(row)

    rng = random.Random(SEED)
    train, val = [], []
    for fine in sorted(by_class):
        groups = group_similar(by_class[fine], HASH_DISTANCE)
        class_train, class_val = split_class(groups, VAL_SHARE, rng)
        train.extend(class_train)
        val.extend(class_val)
    return {"train": sorted(train), "val": sorted(val), "test": read_list("test")}


def save_split(rows: list[Row], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["path", "fine", "coarse"])
        writer.writerows(rows)


def main() -> None:
    for name, rows in make_splits().items():
        save_split(rows, SPLITS_DIR / f"{name}.csv")
        classes = len({fine for _, fine, _ in rows})
        print(f"{name:<5} {len(rows):>5} zdjęć  {classes} klas")


if __name__ == "__main__":
    main()

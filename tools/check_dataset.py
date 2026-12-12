"""
Sprawdza kopię zbioru w data/GroceryStoreDataset: każde zdjęcie z list
train.txt, val.txt i test.txt musi istnieć. Wypisuje liczbę klas oraz liczbę
zdjęć i klas w każdym podziale.

read_split czyta jeden plik listy, w którym każdy wiersz ma postać
"ścieżka, id klasy, id grupy ogólnej". main liczy klasy z classes.csv,
sprawdza pliki i zwraca kod 1, gdy któregoś brakuje.

Użycie: python tools/check_dataset.py
"""

import csv
import sys
from collections import Counter
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "GroceryStoreDataset"


def read_split(name: str) -> list[tuple[str, int, int]]:
    rows = []
    for line in (DATA_DIR / f"{name}.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            path, fine, coarse = (part.strip() for part in line.split(","))
            rows.append((path, int(fine), int(coarse)))
    return rows


def main() -> int:
    with open(DATA_DIR / "classes.csv", newline="", encoding="utf-8") as handle:
        classes = list(csv.DictReader(handle))
    coarse = {row["Coarse Class ID (int)"] for row in classes}
    print(f"Klasy: {len(classes)} szczegółowych, {len(coarse)} grup ogólnych")

    missing_total = 0
    for split in ("train", "val", "test"):
        rows = read_split(split)
        counts = Counter(fine for _, fine, _ in rows)
        missing = sum(1 for path, _, _ in rows if not (DATA_DIR / path).exists())
        missing_total += missing
        print(
            f"{split:<5} {len(rows):>5} zdjęć  {len(counts):>2} klas  "
            f"{min(counts.values())}-{max(counts.values())} na klasę  brakuje {missing}"
        )

    print("Stan: OK" if missing_total == 0 else f"Stan: problem (brakuje {missing_total} plików)")
    return 0 if missing_total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

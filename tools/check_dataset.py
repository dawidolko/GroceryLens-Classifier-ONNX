"""
Checks the dataset copy in data/GroceryStoreDataset: every listed image
must exist. Prints the number of images and classes in each split.

Usage: python tools/check_dataset.py
"""

import csv
import sys
from collections import Counter
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "GroceryStoreDataset"


def read_split(name: str) -> list[tuple[str, int, int]]:
    """
    Reads train.txt, val.txt or test.txt: one "path, fine id, coarse id" per line.
    """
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
    print(f"Classes: {len(classes)} fine, {len(coarse)} coarse")

    missing_total = 0
    for split in ("train", "val", "test"):
        rows = read_split(split)
        counts = Counter(fine for _, fine, _ in rows)
        missing = sum(1 for path, _, _ in rows if not (DATA_DIR / path).exists())
        missing_total += missing
        print(
            f"{split:<5} {len(rows):>5} images  {len(counts):>2} classes  "
            f"{min(counts.values())}-{max(counts.values())} per class  {missing} missing"
        )

    print("Status: OK" if missing_total == 0 else f"Status: Problem ({missing_total} files missing)")
    return 0 if missing_total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

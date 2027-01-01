"""
Ile traci model INT8, gdy zdjęcie jest obrócone o 90 stopni.

Telefon często zapisuje zdjęcie bokiem i dopisuje w EXIF, jak je pokazać. Skrypt
liczy accuracy na zbiorze testowym dla zdjęć prostych i obróconych, z preprocessingiem
z API. Różnica mówi, po co api/main.py obraca zdjęcie według EXIF przed predykcją.

Wynik: results/rotation.csv.

Użycie: python -m tools.check_rotation
"""

from PIL import Image

from api.preprocess import preprocess
from src.config import DATA_DIR, MODELS_DIR
from src.images import read_split
from src.metrics import save_table
from src.runtime import open_session


def accuracy(session, rows: list, degrees: int) -> float:
    correct = 0
    for path, label in rows:
        with Image.open(DATA_DIR / path) as image:
            batch = preprocess(image.rotate(degrees, expand=True))
        correct += session.run(None, {"image": batch})[0].argmax() == label
    return round(float(correct / len(rows)), 4)


def main() -> None:
    session = open_session(MODELS_DIR / "grocerylens_int8.onnx")
    rows = read_split("test")
    results = [{"rotation": degrees, "accuracy": accuracy(session, rows, degrees)} for degrees in (0, 90)]
    print(results)
    save_table("rotation", results)


if __name__ == "__main__":
    main()

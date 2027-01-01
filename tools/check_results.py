"""
Przelicza accuracy modeli ONNX na całym zbiorze testowym i porównuje z zapisanym wynikiem.

Dla każdego z 2485 zdjęć robi to samo co API: preprocessing w NumPy, model, najlepsza
klasa. Potem liczy, ile odpowiedzi zgadza się z kolumną fine z data/splits/test.csv.
Wystarczą biblioteki z api/requirements.txt, bez PyTorch. Niczego nie zapisuje.

Użycie: python -m tools.check_results
"""

import csv
import json
from pathlib import Path

import onnxruntime as ort
from PIL import Image

from api.preprocess import preprocess

DATA_DIR = Path("data/GroceryStoreDataset")


def accuracy(session: ort.InferenceSession, rows: list[dict]) -> float:
    correct = 0
    for row in rows:
        with Image.open(DATA_DIR / row["path"]) as image:
            logits = session.run(None, {"image": preprocess(image)})[0]
        correct += logits.argmax() == int(row["fine"])
    return correct / len(rows)


def main() -> None:
    with open("data/splits/test.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    saved = json.loads(Path("models/model_info.json").read_text(encoding="utf-8"))["metrics"]
    print(f"Zdjęcia testowe: {len(rows)}")
    for variant in ("fp32", "int8"):
        session = ort.InferenceSession(f"models/grocerylens_{variant}.onnx", providers=["CPUExecutionProvider"])
        print(f"{variant}: policzone {accuracy(session, rows):.4f}, zapisane {saved[variant]['accuracy']:.4f}")


if __name__ == "__main__":
    main()

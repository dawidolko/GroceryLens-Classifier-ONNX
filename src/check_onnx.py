"""
Zgodność PyTorch i ONNX Runtime na całym zbiorze testowym.

compare        największa i średnia różnica oraz liczba wartości poza tolerancją
               rtol=1e-3, atol=1e-5; liczone osobno dla logitów i prawdopodobieństw
disagreements  zdjęcia, dla których oba modele wskazały inną klasę, razem z różnicą
               między dwiema najlepszymi klasami; mała różnica oznacza granicę decyzji

Logit bliski zera ma prawie zerową tolerancję względną, więc pojedyncze wartości mogą ją
przekroczyć samym zaokrągleniem float32. Dlatego assert_allclose sprawdza na końcu
prawdopodobieństwa, czyli to, co zwraca API.

Wynik: results/onnx_agreement.json.

Użycie: python -m src.check_onnx
"""

import json

import numpy as np

from src.config import MODELS_DIR, RESULTS_DIR
from src.images import eval_transform, make_loader, open_split, read_split
from src.metrics import softmax
from src.model import load_model, predict
from src.runtime import open_session, predict_onnx

RTOL = 1e-3
ATOL = 1e-5


def compare(expected: np.ndarray, actual: np.ndarray) -> dict:
    difference = np.abs(expected - actual)
    outside = difference > ATOL + RTOL * np.abs(expected)
    return {
        "max_difference": float(difference.max()),
        "mean_difference": float(difference.mean()),
        "values_outside_tolerance": int(outside.sum()),
        "values_total": int(outside.size),
    }


def disagreements(expected: np.ndarray, actual: np.ndarray) -> list[dict]:
    rows = read_split("test")
    best = np.sort(softmax(expected), axis=1)
    return [
        {"path": rows[i][0], "margin": round(float(best[i, -1] - best[i, -2]), 6)}
        for i in np.where(expected.argmax(1) != actual.argmax(1))[0]
    ]


def main() -> None:
    loader = make_loader(open_split("test", eval_transform))
    expected, _ = predict(load_model("resnet18_best"), loader, "cpu")
    actual, _ = predict_onnx(open_session(MODELS_DIR / "grocerylens_fp32.onnx"), loader)
    result = {
        "images": len(expected),
        "logits": compare(expected, actual),
        "probabilities": compare(softmax(expected), softmax(actual)),
        "same_predictions": float((expected.argmax(1) == actual.argmax(1)).mean()),
        "disagreements": disagreements(expected, actual),
    }
    (RESULTS_DIR / "onnx_agreement.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    np.testing.assert_allclose(softmax(actual), softmax(expected), rtol=RTOL, atol=ATOL)
    print("assert_allclose: zgodne")


if __name__ == "__main__":
    main()

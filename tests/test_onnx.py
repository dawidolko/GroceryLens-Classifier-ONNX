"""
Testy modeli ONNX na prawdziwych zdjęciach ze zbioru testowego (co 12. zdjęcie, 208 sztuk).

Cały zbiór testowy sprawdza src/check_onnx.py i src/quantize.py; tu ten sam test
w wersji, która trwa kilka sekund. Sprawdzamy też, że plik przechodzi onnx.checker,
że batch jest dynamiczny i że zdjęcie w batchu daje taki sam wynik jak samo.
"""

import numpy as np
import onnx
import pytest
import torch
from torch.utils.data import Subset

from src.check_onnx import ATOL, RTOL
from src.config import MODELS_DIR, NUM_CLASSES
from src.images import eval_transform, make_loader, open_split
from src.metrics import softmax
from src.model import load_model, predict
from src.runtime import open_session, predict_onnx


@pytest.fixture(scope="module")
def loader():
    dataset = open_split("test", eval_transform)
    return make_loader(Subset(dataset, range(0, len(dataset), 12)))


@pytest.fixture(scope="module")
def torch_logits(loader):
    return predict(load_model("resnet18_best"), loader, "cpu")[0]


@pytest.mark.parametrize("name", ["fp32", "int8"])
def test_file_is_a_valid_onnx_model(name):
    onnx.checker.check_model(onnx.load(MODELS_DIR / f"grocerylens_{name}.onnx"))


def test_fp32_gives_the_same_probabilities_as_pytorch(loader, torch_logits):
    logits, _ = predict_onnx(open_session(MODELS_DIR / "grocerylens_fp32.onnx"), loader)
    np.testing.assert_allclose(softmax(logits), softmax(torch_logits), rtol=RTOL, atol=ATOL)
    assert (logits.argmax(1) == torch_logits.argmax(1)).all()


def test_int8_agrees_with_pytorch_on_most_images(loader, torch_logits):
    logits, _ = predict_onnx(open_session(MODELS_DIR / "grocerylens_int8.onnx"), loader)
    assert (logits.argmax(1) == torch_logits.argmax(1)).mean() >= 0.95


@pytest.mark.parametrize("name", ["fp32", "int8"])
def test_batch_size_is_dynamic(name):
    session = open_session(MODELS_DIR / f"grocerylens_{name}.onnx")
    images = torch.randn(3, 3, 224, 224, generator=torch.Generator().manual_seed(1)).numpy()
    together = session.run(None, {"image": images})[0]
    alone = session.run(None, {"image": images[1:2]})[0]
    assert together.shape == (3, NUM_CLASSES)
    np.testing.assert_allclose(together[1:2], alone, rtol=1e-3, atol=1e-4)

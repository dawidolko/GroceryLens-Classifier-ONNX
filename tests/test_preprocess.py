"""
Preprocessing API (Pillow i NumPy) musi dawać ten sam tensor co transformacja z torchvision,
na której model był oceniany. Sprawdzamy zdjęcia ze zbioru w obu rozmiarach oraz sztuczne
obrazy: poziomy, pionowy, o nieparzystych bokach i czarno-biały.
"""

import numpy as np
import pytest
from PIL import Image
from torchvision import transforms

from api.preprocess import preprocess
from src.config import DATA_DIR, RESIZE
from src.images import eval_transform, read_split

reference = transforms.Compose([transforms.Resize(RESIZE), eval_transform])


def assert_same(image: Image.Image) -> None:
    expected = reference(image.convert("RGB")).unsqueeze(0).numpy()
    np.testing.assert_allclose(preprocess(image), expected, atol=1e-6)


@pytest.mark.parametrize("path", [path for path, _ in read_split("test")[::250]])
def test_dataset_images(path):
    with Image.open(DATA_DIR / path) as image:
        assert_same(image)


@pytest.mark.parametrize("size, mode", [((640, 480), "RGB"), ((481, 641), "RGB"), ((257, 999), "RGB"), ((300, 300), "L")])
def test_other_shapes(size, mode):
    channels = (size[1], size[0]) if mode == "L" else (size[1], size[0], 3)
    pixels = np.random.default_rng(42).integers(0, 256, channels, dtype=np.uint8)
    assert_same(Image.fromarray(pixels))

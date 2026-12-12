"""
Preprocessing zdjęć dla API, napisany tylko w Pillow i NumPy (bez PyTorch).

Musi dawać ten sam tensor co transformacja walidacyjna z uczenia:
Resize(256) -> CenterCrop(224) -> ToTensor() -> Normalize(średnia i odchylenie ImageNet).

resize_shorter_side  skaluje zdjęcie tak, żeby krótszy bok miał `size` pikseli,
                     z zachowaniem proporcji, tak samo jak Resize(int) w torchvision
center_crop          wycina środkowy kwadrat size x size, z tym samym zaokrągleniem
                     co CenterCrop w torchvision
preprocess           zamienia zdjęcie PIL na batch float32 o kształcie (1, 3, 224, 224):
                     piksele 0-255 -> 0-1, normalizacja, zmiana osi HWC -> CHW
"""

import numpy as np
from PIL import Image

RESIZE = 256
CROP = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def resize_shorter_side(image: Image.Image, size: int) -> Image.Image:
    width, height = image.size
    if width <= height:
        new_size = (size, int(size * height / width))
    else:
        new_size = (int(size * width / height), size)
    return image.resize(new_size, Image.BILINEAR)


def center_crop(image: Image.Image, size: int) -> Image.Image:
    width, height = image.size
    left = int(round((width - size) / 2.0))
    top = int(round((height - size) / 2.0))
    return image.crop((left, top, left + size, top + size))


def preprocess(image: Image.Image) -> np.ndarray:
    image = center_crop(resize_shorter_side(image.convert("RGB"), RESIZE), CROP)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - MEAN) / STD
    return array.transpose(2, 0, 1)[np.newaxis].astype(np.float32)

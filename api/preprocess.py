"""
Image preprocessing for the API, written with Pillow and NumPy only.

It must give the same tensor as the validation transform used in training:
Resize(256) -> CenterCrop(224) -> ToTensor() -> Normalize(ImageNet mean, std).
"""

import numpy as np
from PIL import Image

RESIZE = 256
CROP = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def resize_shorter_side(image: Image.Image, size: int) -> Image.Image:
    """
    Scales the image so its shorter side equals `size`, keeping the aspect
    ratio, the same way torchvision's Resize(int) does for PIL images.
    """
    width, height = image.size
    if width <= height:
        new_size = (size, int(size * height / width))
    else:
        new_size = (int(size * width / height), size)
    return image.resize(new_size, Image.BILINEAR)


def center_crop(image: Image.Image, size: int) -> Image.Image:
    """
    Cuts the central size x size square, rounding like torchvision's CenterCrop.
    """
    width, height = image.size
    left = int(round((width - size) / 2.0))
    top = int(round((height - size) / 2.0))
    return image.crop((left, top, left + size, top + size))


def preprocess(image: Image.Image) -> np.ndarray:
    """
    Turns a PIL image into a float32 batch of shape (1, 3, 224, 224).
    """
    image = center_crop(resize_shorter_side(image.convert("RGB"), RESIZE), CROP)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - MEAN) / STD
    return array.transpose(2, 0, 1)[np.newaxis].astype(np.float32)

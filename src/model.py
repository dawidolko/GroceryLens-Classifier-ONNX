"""
Model: ResNet-18 z nową warstwą końcową na 81 klas.

device          cuda (Colab), mps (Mac) albo cpu
build_model     trzy strategie z laboratorium 9:
                  frozen    wagi z ImageNet zamrożone, uczymy tylko nową warstwę fc
                  finetune  start z wag ImageNet, uczymy całą sieć
                  scratch   ta sama sieć z losowymi wagami (baseline bez pretrenowania)
load_model      wczytuje zapisane wagi i przełącza sieć w tryb eval
predict         logity dla całego zbioru w kolejności zdjęć i prawdziwe klasy
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

from src.config import MODELS_DIR, NUM_CLASSES


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def build_model(strategy: str) -> nn.Module:
    weights = None if strategy == "scratch" else "IMAGENET1K_V1"
    model = models.resnet18(weights=weights)
    if strategy == "frozen":
        for param in model.parameters():
            param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model


def load_model(name: str, where: str = "cpu") -> nn.Module:
    model = build_model("scratch")
    state = torch.load(MODELS_DIR / f"{name}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(where).eval()


def predict(model: nn.Module, loader: DataLoader, where: str) -> tuple[np.ndarray, np.ndarray]:
    logits, labels = [], []
    model.eval()
    with torch.inference_mode():
        for images, targets in loader:
            logits.append(model(images.to(where)).cpu().numpy())
            labels.append(targets.numpy())
    return np.concatenate(logits), np.concatenate(labels)

"""
Uruchamianie modeli ONNX na CPU, wspólne dla testu zgodności, kwantyzacji i benchmarku.

open_session    sesja ONNX Runtime z ustaloną liczbą wątków
predict_onnx    logity dla całego zbioru, w tej samej kolejności co predict z src/model.py
"""

from pathlib import Path

import numpy as np
import onnxruntime as ort
from torch.utils.data import DataLoader


def open_session(path: Path, threads: int = 4) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def predict_onnx(session: ort.InferenceSession, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    logits, labels = [], []
    for images, targets in loader:
        logits.append(session.run(None, {"image": images.numpy()})[0])
        labels.append(targets.numpy())
    return np.concatenate(logits), np.concatenate(labels)

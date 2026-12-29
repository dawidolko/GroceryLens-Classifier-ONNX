"""
Kwantyzacja modelu ONNX z FP32 do INT8 i porównanie metryk na teście.

calibration_images  300 zdjęć losowanych z train (stałe ziarno), po transformacji walidacyjnej
CalibrationReader   podaje te zdjęcia po jednym funkcji quantize_static, która na nich
                    mierzy zakresy wartości wyjść każdej warstwy
quantize            model przygotowany przez quant_pre_process, potem dwa warianty:
                      statyczny   wagi i aktywacje w INT8, osobna skala dla każdego
                                  kanału (per-channel), format QDQ
                      dynamiczny  tylko do porównania; skalę aktywacji liczy w locie
measure             accuracy, macro-F1, top-5 i odsetek predykcji zgodnych z FP32

API używa wersji statycznej (models/grocerylens_int8.onnx).
Wynik: results/quantization.csv i metryki INT8 w models/model_info.json.

Użycie: python -m src.quantize
"""

import json
import random

from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
from torchvision import transforms

from src.config import DATA_DIR, MODELS_DIR, RESIZE, SEED
from src.images import eval_transform, make_loader, open_split, read_split
from src.metrics import save_table, scores
from src.runtime import open_session, predict_onnx

CALIBRATION_IMAGES = 300
FP32 = MODELS_DIR / "grocerylens_fp32.onnx"
STATIC = MODELS_DIR / "grocerylens_int8.onnx"
DYNAMIC = MODELS_DIR / "grocerylens_int8_dynamic.onnx"


def calibration_images() -> list:
    rows = random.Random(SEED).sample(read_split("train"), CALIBRATION_IMAGES)
    transform = transforms.Compose([transforms.Resize(RESIZE), eval_transform])
    images = []
    for path, _ in rows:
        with Image.open(DATA_DIR / path) as image:
            images.append(transform(image.convert("RGB")).unsqueeze(0).numpy())
    return images


class CalibrationReader(CalibrationDataReader):
    def __init__(self):
        self.images = iter(calibration_images())

    def get_next(self):
        image = next(self.images, None)
        return None if image is None else {"image": image}


def quantize() -> None:
    prepared = MODELS_DIR / "prepared.onnx"
    quant_pre_process(str(FP32), str(prepared))
    quantize_static(
        str(prepared),
        str(STATIC),
        CalibrationReader(),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    quantize_dynamic(str(prepared), str(DYNAMIC), weight_type=QuantType.QUInt8)
    prepared.unlink()


def measure() -> list[dict]:
    loader = make_loader(open_split("test", eval_transform))
    rows, reference = [], None
    for name, path in [("FP32", FP32), ("INT8 statyczna", STATIC), ("INT8 dynamiczna", DYNAMIC)]:
        logits, labels = predict_onnx(open_session(path), loader)
        predicted = logits.argmax(1)
        reference = predicted if reference is None else reference
        rows.append({"model": name, "size_mb": round(path.stat().st_size / 1e6, 1), **scores(logits, labels),
                     "same_as_fp32": round(float((predicted == reference).mean()), 4)})
        print(rows[-1])
    return rows


def main() -> None:
    quantize()
    rows = measure()
    save_table("quantization", rows)
    path = MODELS_DIR / "model_info.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    info["metrics"]["int8"] = {key: rows[1][key] for key in ("accuracy", "macro_f1")}
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

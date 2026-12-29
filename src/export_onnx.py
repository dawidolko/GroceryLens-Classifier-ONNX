"""
Eksport najlepszego modelu z PyTorch do ONNX.

export        torch.onnx.export z eksporterem dynamo (TorchDynamo); pierwszy wymiar
              wejścia i wyjścia jest dynamiczny, więc model przyjmuje dowolny batch
describe      sprawdza plik funkcją onnx.checker i wypisuje opset, wejście i wyjście
write_info    models/model_info.json dla API: klasy, próg "unknown" i metryki FP32;
              metryki INT8 dopisuje src/quantize.py

Użycie: python -m src.export_onnx
"""

import json
from pathlib import Path

import onnx
import torch

from src.config import CROP, MODELS_DIR, RESULTS_DIR
from src.images import class_names
from src.model import load_model

OPSET = 18


def export(path: Path) -> None:
    model = load_model("resnet18_best")
    example = torch.randn(2, 3, CROP, CROP)
    torch.onnx.export(
        model,
        (example,),
        path,
        dynamo=True,
        opset_version=OPSET,
        input_names=["image"],
        output_names=["logits"],
        dynamic_shapes=({0: torch.export.Dim("batch")},),
        external_data=False,
    )


def describe(path: Path) -> None:
    model = onnx.load(path)
    onnx.checker.check_model(model, full_check=True)
    print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB, opset {model.opset_import[0].version}, "
          f"producent {model.producer_name}, węzły {len(model.graph.node)}")
    for value in [*model.graph.input, *model.graph.output]:
        shape = [dim.dim_param or dim.dim_value for dim in value.type.tensor_type.shape.dim]
        print(f"  {value.name}: {shape}")


def write_info() -> None:
    summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    info = {
        "name": "GroceryLens",
        "version": "1.0.0",
        "backbone": "resnet18",
        "classes": class_names(),
        "unknown_threshold": summary["unknown"]["threshold"],
        "metrics": {"fp32": {key: summary["test"][key] for key in ("accuracy", "macro_f1")}},
    }
    (MODELS_DIR / "model_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    path = MODELS_DIR / "grocerylens_fp32.onnx"
    export(path)
    describe(path)
    write_info()


if __name__ == "__main__":
    main()

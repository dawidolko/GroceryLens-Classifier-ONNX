# Models

Files the API expects in this folder:

| File | Made by | Used by |
|---|---|---|
| `resnet18_best.pt` | `src/train.py` | export, evaluation (not copied into Docker) |
| `grocerylens_fp32.onnx` | `src/export_onnx.py` | API with `MODEL_VARIANT=fp32` |
| `grocerylens_int8.onnx` | `src/quantize.py` | API with `MODEL_VARIANT=int8` (default) |
| `model_info.json` | `src/export_onnx.py` | API `/model-info` and `unknown` threshold |

`model_info.json` format:

```json
{
  "name": "GroceryLens",
  "version": "1.0.0",
  "backbone": "resnet18",
  "classes": ["Golden-Delicious", "Granny-Smith", "..."],
  "unknown_threshold": 0.5,
  "metrics": {
    "fp32": {"accuracy": 0.0, "macro_f1": 0.0},
    "int8": {"accuracy": 0.0, "macro_f1": 0.0}
  }
}
```

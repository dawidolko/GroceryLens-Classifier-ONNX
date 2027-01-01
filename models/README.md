# Modele

Pliki, których API szuka w tym katalogu:

| Plik | Tworzy go | Używa go |
|---|---|---|
| `resnet18_best.pt` | `src/train.py` | eksport, ewaluacja (nie trafia do Dockera) |
| `grocerylens_fp32.onnx` | `src/export_onnx.py` | API z `MODEL_VARIANT=fp32` |
| `grocerylens_int8.onnx` | `src/quantize.py` | API z `MODEL_VARIANT=int8` (domyślnie) |
| `model_info.json` | `src/export_onnx.py` | API: `/model-info` i próg `unknown` |

Pola `model_info.json`:

| Pole | Zawartość |
|---|---|
| `name`, `version`, `backbone` | nazwa, wersja i sieć, na której oparto model |
| `classes` | 81 nazw klas w kolejności wyjść modelu |
| `unknown_threshold` | próg pewności wybrany w walidacji krzyżowej po scenach |
| `metrics.fp32`, `metrics.int8` | `accuracy` i `macro_f1` na zbiorze testowym |

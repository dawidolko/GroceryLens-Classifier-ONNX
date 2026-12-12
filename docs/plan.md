# Work plan

Rule: the simplest solution that meets the requirements. Training code follows lab 9 (transfer learning with ResNet-18).

## Files and estimated size

| File | Purpose | Requirement | Lines | Status |
|---|---|---|---|---|
| `tools/check_dataset.py` | dataset copy check, split sizes | 1. Data | ~55 | done |
| `notebooks/01_eda.ipynb` | class balance, examples, resolutions, duplicates | 1. Data | ~120 | |
| `src/config.py` | paths, seed, class names, ImageNet mean and std | shared | ~30 | |
| `src/data.py` | split files, our train/val split, `Dataset`, transforms | 1. Data | ~90 | |
| `src/train.py` | frozen backbone and fine-tuning, weights and learning curves | 2. Transfer learning | ~150 | |
| `src/baseline.py` | majority class and ResNet-18 without pretraining | 2. Baseline | ~40 | |
| `src/evaluate.py` | macro-F1, accuracy, confusion matrix, `unknown` threshold, 10 worst examples | 2. and category A | ~120 | |
| `src/export_onnx.py` | `torch.onnx.export` with dynamic batch, `onnx.checker`, `model_info.json` | 3. ONNX | ~50 | |
| `src/check_onnx.py` | PyTorch ↔ ONNX Runtime agreement on the whole test set | 4. Agreement | ~70 | |
| `src/quantize.py` | static INT8 (300 calibration images) and dynamic INT8 | 6. Quantization | ~80 | |
| `src/benchmark.py` | CPU timing of PyTorch, ORT FP32, ORT INT8; batch 1 and 8 | 5. Benchmark | ~110 | |
| `api/preprocess.py` | preprocessing with NumPy and Pillow | 7. API | ~50 | done |
| `api/main.py` | `/predict`, `/health`, `/model-info`, input validation | 7. API | ~120 | done |
| `docker/Dockerfile`, `docker-compose.yml` | image with onnxruntime only | 8. Docker | ~35 | done |
| `tools/predict.sh` | sends a photo to the API | 7. API | ~15 | done |
| `tests/` | ONNX agreement, preprocessing, `/predict` on 3 photos | 9. Tests | ~90 | |
| **Total** | | | **~1,200** | |

Plus the report (6–10 pages), decision log, experiment log (CSV) and error analysis.

## Order of work

| Deadline | Step | What to learn |
|---|---|---|
| 22.12 | declaration, repository, EDA | pandas, plots, data leakage |
| 07.01 | baselines, two training strategies, test results | lab 9: `requires_grad`, `StepLR`, macro-F1 |
| 14.01 | ONNX, agreement test, INT8, benchmark | `torch.onnx.export`, `onnxruntime`, `quantize_static` |
| 21.01 | API with the real model, tests, report | FastAPI, `docker compose`, `pytest` |

## Simplifications

- Model: **ResNet-18** from lab 9; it quantizes well with static INT8.
- Web path (FastAPI in Docker), no embedded or mobile app.
- Training in Google Colab (T4 GPU), benchmark on the laptop CPU.
- Experiment log in one CSV file instead of MLflow.

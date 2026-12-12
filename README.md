# GroceryLens – grocery product classifier (PyTorch → ONNX → INT8)

Image classification of fruits, vegetables and packaged products photographed with a smartphone in grocery stores. The model is trained with transfer learning in PyTorch, exported to ONNX, quantized to INT8 and served by a FastAPI app in Docker that needs only ONNX Runtime (no PyTorch).

Course project for **Image Analysis and Processing (AiPO), 2026/2027**.

| | |
|---|---|
| Category | **A. Image classification** |
| Dataset | **A9 – Grocery Store Dataset** (Klasson et al., WACV 2019) |
| Classes | 81 fine-grained classes, grouped into 42 coarse classes |
| Images | 5,125 (train 2,640 · val 296 · test 2,485), about 128 MB |
| License | MIT |
| Main metrics | macro-F1, accuracy |
| Status | Work in progress |

## Dataset

Source: <https://github.com/marcusklasson/GroceryStoreDataset>
Paper: M. Klasson, C. Zhang, H. Kjellström, *A Hierarchical Grocery Store Image Dataset with Visual and Semantic Labels*, WACV 2019, [arXiv:1901.00711](https://arxiv.org/abs/1901.00711).

The authors publish an official train/val/test split with public test labels. First findings, to be expanded in the EDA:

- the official validation set covers only 60 of the 81 classes (3–6 images per class), so it cannot be used alone to pick hyperparameters or the "unknown" threshold;
- classes are imbalanced: 16–70 training images per class;
- many packaged classes differ only by a label on almost identical cartons (e.g. several Arla milk variants), so most errors are expected between fine classes of the same coarse class.

The dataset is not stored in this repository. It is downloaded by a script into `data/` (ignored by git).

## Pipeline

- [ ] Data: fixed-seed split, EDA (class balance, duplicates, leakage between splits, reference result from the literature)
- [ ] Baselines: majority class and a model without pretraining
- [ ] Transfer learning: frozen backbone + new head vs fine-tuning, learning curves, macro-F1 and accuracy on test
- [ ] "Unknown" rejection: confidence threshold chosen on validation data, confusion matrix
- [ ] ONNX export with dynamic batch size, `onnx.checker`, Netron screenshot
- [ ] PyTorch ↔ ONNX Runtime agreement on the whole test set
- [ ] INT8 quantization: static (calibrated on train samples) and dynamic, metrics before and after
- [ ] CPU benchmark: PyTorch, ORT FP32, ORT INT8; batch 1 and 8; median and p95
- [ ] API: `POST /predict` (top-k classes or `unknown`), `GET /health`, `GET /model-info`; preprocessing in NumPy/Pillow
- [ ] Docker: `docker compose up`, image with onnxruntime only
- [ ] Tests (pytest), report, `DECISIONS.md`, experiment log, error analysis, `AI_USAGE.md`

## Planned layout

```
data/            dataset (downloaded, not in git)
notebooks/       EDA and training notebooks (Colab/Kaggle GPU)
src/             training, export, quantization and benchmark scripts
api/             FastAPI app and preprocessing without PyTorch
models/          trained checkpoint and ONNX models
tests/           pytest: ONNX agreement and /predict
reports/         report, benchmark tables, figures
```

## Schedule

| Date | Milestone |
|---|---|
| 22.12.2026 | Dataset declaration and repository link |
| 07.01.2027 | Checkpoint 1: trained PyTorch model, metrics, training report |
| 14.01.2027 | Checkpoint 2: ONNX export, agreement test, INT8 model, benchmark |
| 21.01.2027 | Finished project |

## Author

Dawid Olko

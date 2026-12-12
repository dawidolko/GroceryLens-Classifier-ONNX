# GroceryLens – grocery product classifier (PyTorch → ONNX → INT8)

Recognises fruits, vegetables and packaged products from a smartphone photo taken in a grocery store. The model is trained with transfer learning in PyTorch, exported to ONNX, quantized to INT8 and served by a FastAPI app in Docker that needs only ONNX Runtime (no PyTorch). Photos that do not look like any known product get the answer `unknown`.

Course project for **Image Analysis and Processing (AiPO), 2026/2027**.

<table>
  <tr>
    <td align="center"><img src="data/GroceryStoreDataset/train/Fruit/Banana/Banana_001.jpg" width="140" alt="Banana"><br><sub>Banana</sub></td>
    <td align="center"><img src="data/GroceryStoreDataset/train/Fruit/Apple/Granny-Smith/Granny-Smith_001.jpg" width="140" alt="Granny Smith"><br><sub>Granny Smith</sub></td>
    <td align="center"><img src="data/GroceryStoreDataset/train/Fruit/Lemon/Lemon_001.jpg" width="140" alt="Lemon"><br><sub>Lemon</sub></td>
    <td align="center"><img src="data/GroceryStoreDataset/train/Vegetables/Tomato/Vine-Tomato/Vine-Tomato_001.jpg" width="140" alt="Vine tomato"><br><sub>Vine tomato</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="data/GroceryStoreDataset/train/Vegetables/Pepper/Green-Bell-Pepper/Green-Bell-Pepper_001.jpg" width="140" alt="Green bell pepper"><br><sub>Green bell pepper</sub></td>
    <td align="center"><img src="data/GroceryStoreDataset/train/Vegetables/Onion/Yellow-Onion/Yellow-Onion_001.jpg" width="140" alt="Yellow onion"><br><sub>Yellow onion</sub></td>
    <td align="center"><img src="data/GroceryStoreDataset/train/Packages/Milk/Arla-Standard-Milk/Arla-Standard-Milk_001.jpg" width="140" alt="Arla standard milk"><br><sub>Arla standard milk</sub></td>
    <td align="center"><img src="data/GroceryStoreDataset/train/Packages/Oatghurt/Oatly-Natural-Oatghurt/Oatly-Natural-Oatghurt_001.jpg" width="140" alt="Oatly oatghurt"><br><sub>Oatly oatghurt</sub></td>
  </tr>
</table>

| | |
|---|---|
| Category | **A. Image classification** |
| Dataset | **A9 – Grocery Store Dataset** ([data/GroceryStoreDataset](data/GroceryStoreDataset)) |
| Classes | 81 fine-grained classes in 42 coarse classes (fruits, vegetables, packages) |
| Images | 5,125: train 2,640 · val 296 · test 2,485 |
| License | MIT, © 2019 Marcus Klasson |
| Main metrics | macro-F1, accuracy |
| Reference result | 84.0% accuracy, fine-tuned DenseNet-169, official test split ([paper](https://arxiv.org/abs/1901.00711), Table 3) |
| Status | Work in progress |

## Dataset

The images were taken with a smartphone camera in 18 grocery stores, from different distances and angles, often with clutter in the background or the product held in a hand. The dataset is included in this repository under [data/GroceryStoreDataset](data/GroceryStoreDataset), so nothing has to be downloaded.

The authors' split keeps all photos of one class from one store in the same set, so the test set shows products in stores the model has not seen for that class. What makes the dataset tricky:

- the official validation set covers only 60 of the 81 classes (3–6 images each), so the validation data for tuning is carved out of the training set instead;
- classes are imbalanced: 16–70 training images per class;
- several packaged products (e.g. Arla milk variants) differ only by a label on an almost identical carton.

Details: [docs/dataset.md](docs/dataset.md).

## Pipeline

- [ ] Data: fixed-seed train/val split, EDA (class balance, duplicates, leakage between splits)
- [ ] Baselines: majority class and the same network without pretraining
- [ ] Transfer learning: frozen backbone + new head vs fine-tuning, learning curves, macro-F1 and accuracy on test
- [ ] `unknown` rejection: confidence threshold chosen on validation data, confusion matrix
- [ ] ONNX export with dynamic batch size, `onnx.checker`, Netron screenshot
- [ ] PyTorch ↔ ONNX Runtime agreement on the whole test set
- [ ] INT8 quantization: static (calibrated on training images) and dynamic, metrics before and after
- [ ] CPU benchmark: PyTorch, ORT FP32, ORT INT8; batch 1 and 8; median and p95
- [ ] API: `POST /predict` (top-k classes or `unknown`), `GET /health`, `GET /model-info`; preprocessing in NumPy/Pillow
- [ ] Docker: `docker compose up`, image with onnxruntime only
- [ ] Tests (pytest), report, decision log, experiment log, error analysis, AI usage

## Repository layout

```
data/            Grocery Store Dataset (copy, MIT)
docs/            project documentation: dataset card, plan, decisions, AI usage
notebooks/       EDA and training notebooks (Colab GPU)
src/             training, export, quantization and benchmark scripts
api/             FastAPI app and preprocessing without PyTorch
models/          trained checkpoint and ONNX models
tests/           pytest: ONNX agreement and /predict
reports/         report, benchmark tables, figures
```

## Documentation (in Polish)

- [Dataset card](docs/dataset.md)
- [Work plan](docs/plan.md)
- [Decision log](docs/DECISIONS.md)
- [AI usage](docs/AI_USAGE.md)

## Schedule

| Date | Milestone |
|---|---|
| 22.12.2026 | Dataset declaration and repository link |
| 07.01.2027 | Checkpoint 1: trained PyTorch model, metrics, training report |
| 14.01.2027 | Checkpoint 2: ONNX export, agreement test, INT8 model, benchmark |
| 21.01.2027 | Finished project |

## Author

Dawid Olko

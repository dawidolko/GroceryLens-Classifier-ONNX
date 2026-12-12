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
| Classes | 81 fine-grained classes in 43 coarse classes (fruits, vegetables, packages) |
| Images | 5,421: train 2,640 · val 296 · test 2,485 (348×348 px, some 348×464) |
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

## Quick start

Requirements: Git and Docker (with Docker Compose).

```bash
git clone https://github.com/dawidolko/GroceryLens-Classifier-ONNX.git
cd GroceryLens-Classifier-ONNX
./start.sh            # Windows: start.bat
```

`start.sh` / `start.bat` run `docker compose up --build`; with the argument `local` they start the API without Docker in a `.venv` instead.

The API starts on <http://localhost:8000>; interactive docs are at <http://localhost:8000/docs>.

```bash
curl http://localhost:8000/health
curl http://localhost:8000/model-info
curl -F "file=@data/GroceryStoreDataset/test/Fruit/Banana/Banana_001.jpg" http://localhost:8000/predict
```

Example answer (illustrative values):

```json
{
  "label": "Banana",
  "unknown_threshold": 0.5,
  "top_k": [
    {"class": "Banana", "probability": 0.97},
    {"class": "Mango", "probability": 0.01},
    {"class": "Lemon", "probability": 0.01}
  ]
}
```

A photo that does not match any product with enough confidence returns `"label": "unknown"`. Wrong file types return 415, broken images 400 and files over 10 MB 413.

Settings (environment variables, e.g. `MODEL_VARIANT=fp32 docker compose up`):

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_VARIANT` | `int8` | which model to load: `fp32` or `int8` |
| `TOP_K` | `3` | number of classes in the answer |
| `MAX_UPLOAD_MB` | `10` | largest accepted file |
| `ORT_THREADS` | `2` | ONNX Runtime threads |

The trained model files are added to `models/` at checkpoint 2 (14.01.2027); until then the API stops at startup with a message about the missing model.

## Development setup

Python 3.12 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python tools/check_dataset.py          # dataset copy and split sizes
uvicorn api.main:app --reload          # API without Docker
tools/predict.sh path/to/photo.jpg     # send a photo to the running API
```

Training runs in Google Colab on a T4 GPU; the notebooks are in `notebooks/`.

## Pipeline

- [ ] Data: fixed-seed train/val split, EDA (class balance, duplicates, leakage between splits)
- [ ] Baselines: majority class and the same network without pretraining
- [ ] Transfer learning: frozen backbone + new head vs fine-tuning, learning curves, macro-F1 and accuracy on test
- [ ] `unknown` rejection: confidence threshold chosen on validation data, confusion matrix
- [ ] ONNX export with dynamic batch size, `onnx.checker`, Netron screenshot
- [ ] PyTorch ↔ ONNX Runtime agreement on the whole test set
- [ ] INT8 quantization: static (calibrated on training images) and dynamic, metrics before and after
- [ ] CPU benchmark: PyTorch, ORT FP32, ORT INT8; batch 1 and 8; median and p95
- [x] API: `POST /predict` (top-k classes or `unknown`), `GET /health`, `GET /model-info`; preprocessing in NumPy/Pillow
- [x] Docker: `docker compose up`, image with onnxruntime only
- [ ] Tests (pytest), report, decision log, experiment log, error analysis, AI usage

## Repository layout

```
api/             FastAPI app and preprocessing without PyTorch
data/            Grocery Store Dataset (copy, MIT)
docker/          Dockerfile (docker-compose.yml is in the root)
docs/            dataset card, work plan, decisions, AI usage, slides
models/          trained checkpoint, ONNX models, model_info.json
notebooks/       EDA and training notebooks (Colab GPU)
src/             training, export, quantization and benchmark scripts
tests/           pytest: ONNX agreement, preprocessing, /predict
tools/           helper scripts (dataset check, sample request)
start.sh / .bat  one-command start (Docker or local .venv)
```

## Documentation

- [Dataset card](docs/dataset.md)
- [Work plan](docs/plan.md)
- [Decision log](docs/DECISIONS.md)
- [AI usage](docs/AI_USAGE.md)
- [Checkpoint slides](docs/presentations)

## Schedule

| Date | Milestone |
|---|---|
| 22.12.2026 | Dataset declaration and repository link |
| 07.01.2027 | Checkpoint 1: trained PyTorch model, metrics, training report |
| 14.01.2027 | Checkpoint 2: ONNX export, agreement test, INT8 model, benchmark |
| 21.01.2027 | Finished project |

## Author

Dawid Olko

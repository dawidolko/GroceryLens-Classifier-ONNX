# Decision log

| # | Date | Decision | Alternatives | Reason | Evidence |
|---|---|---|---|---|---|
| 1 | 2026-12-12 | Category A, image classification | B, C, E | simplest pipeline and metrics, builds on lab 9 | – |
| 2 | 2026-12-12 | Dataset A9 Grocery Store | A13, A7, A1 | MIT license, official split, published reference result, 128 MB | [dataset.md](dataset.md) |
| 3 | 2026-12-12 | Dataset copied into the repo | download script | works right after cloning; MIT allows a copy | `tools/check_dataset.py` |
| 4 | 2026-12-12 | Own stratified train/val split, official test unchanged | official val | official val covers only 60 of 81 classes | [dataset.md](dataset.md) |
| 5 | 2026-12-12 | ResNet-18 backbone | MobileNetV3, EfficientNet-B0 | known from lab 9, simple static INT8 | first training run |
| 6 | 2026-12-12 | FastAPI in Docker, image with onnxruntime only | Raspberry Pi, mobile app | no extra hardware, one command to run | `docker-compose.yml` |

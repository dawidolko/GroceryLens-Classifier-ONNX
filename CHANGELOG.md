# Changelog

## Unreleased

### Added

- FastAPI app with `/predict`, `/health` and `/model-info`; preprocessing in NumPy and Pillow, checked to give the same tensor as the torchvision validation transform.
- `docker/Dockerfile` and `docker-compose.yml` with an onnxruntime-only image; model variant chosen with `MODEL_VARIANT`.
- `tools/check_dataset.py` and `tools/predict.sh`.
- `start.sh` and `start.bat`: one-command start in Docker or a local `.venv`.
- Dataset card, work plan, decision log and AI usage statement in `docs/`.
- Copy of the Grocery Store Dataset (MIT) in `data/GroceryStoreDataset`.

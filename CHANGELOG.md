# Historia zmian

## W przygotowaniu

### Dodane

- Aplikacja FastAPI z `/predict`, `/health` i `/model-info`; preprocessing w NumPy i Pillow, sprawdzony pod kątem zgodności z transformacją walidacyjną torchvision.
- `docker/Dockerfile` i `docker-compose.yml` z obrazem zawierającym tylko onnxruntime; wariant modelu wybierany przez `MODEL_VARIANT`.
- `tools/check_dataset.py` i `tools/predict.sh`.
- `start.sh` i `start.bat`: uruchomienie jednym poleceniem w Dockerze albo w lokalnym `.venv`.
- Opis zbioru, plan pracy, dziennik decyzji i deklaracja użycia AI w `docs/`.
- Prezentacje na checkpointy 07.01 i 14.01 w `docs/presentations/`.
- Logo projektu w `docs/assets/`.
- Kopia Grocery Store Dataset (MIT) w `data/GroceryStoreDataset`.

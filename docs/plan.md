# Plan pracy

Zasada: najprostsze rozwiązanie, które spełnia wymagania. Kod opiera się na laboratorium 9 (uczenie transferowe ResNet-18), żeby dało się go wytłumaczyć linia po linii na obronie.

## Struktura i szacowana liczba linii

| Plik | Co robi | Wymaganie | Linie |
|---|---|---|---|
| `notebooks/01_eda.ipynb` | rozkład klas, przykłady, rozdzielczości, duplikaty | 1. Dane | ~120 |
| `src/config.py` | ścieżki, ziarno, nazwy klas, średnia i odchylenie ImageNet | wspólne | ~30 |
| `src/data.py` | wczytanie list, nasz podział train/val, `Dataset`, transformacje | 1. Dane | ~90 |
| `src/train.py` | uczenie: zamrożony backbone oraz fine-tuning, zapis wag i krzywych | 2. Transfer learning | ~150 |
| `src/baseline.py` | klasa większościowa i ResNet-18 bez pretrenowania | 2. Baseline | ~40 |
| `src/evaluate.py` | macro-F1, accuracy, macierz pomyłek, próg `unknown`, 10 najgorszych przykładów | 2. i kategoria A | ~120 |
| `src/export_onnx.py` | `torch.onnx.export` z dynamicznym batchem, `onnx.checker` | 3. ONNX | ~45 |
| `src/check_onnx.py` | zgodność PyTorch ↔ ONNX Runtime na całym teście | 4. Zgodność | ~70 |
| `src/quantize.py` | INT8: statyczna z kalibracją na 300 zdjęciach i dynamiczna | 6. Kwantyzacja | ~80 |
| `src/benchmark.py` | czasy CPU: PyTorch, ORT FP32, ORT INT8; batch 1 i 8; mediana, p95 | 5. Benchmark | ~110 |
| `api/preprocess.py` | preprocessing w NumPy i Pillow, bez PyTorcha | 7. API | ~35 |
| `api/main.py` | FastAPI: `/predict`, `/health`, `/model-info`, walidacja pliku | 7. API | ~110 |
| `Dockerfile`, `docker-compose.yml`, `requirements-api.txt` | obraz tylko z onnxruntime | 8. Docker | ~35 |
| `tests/` | zgodność ONNX, preprocessing, `/predict` na 3 zdjęciach | 9. Testy | ~90 |
| **Razem** | | | **~1 100** |

Do tego dokumentacja: raport (6–10 stron), `DECISIONS.md`, `AI_USAGE.md`, log eksperymentów (CSV) i analiza błędów.

Mniej więcej połowa kodu (`data.py`, `train.py`, część `evaluate.py`) to kod z laboratorium 9 przystosowany do 81 klas. Nowe rzeczy do nauczenia to ONNX, kwantyzacja, benchmark i FastAPI.

## Kolejność pracy i nauki

| Do kiedy | Krok | Czego się nauczyć |
|---|---|---|
| 22.12 | deklaracja, repozytorium, EDA | `pandas`, wykresy, co to wyciek danych |
| 07.01 | baseline, dwie strategie uczenia, wyniki na teście | lab09: `requires_grad`, `StepLR`, macro-F1 |
| 14.01 | ONNX, test zgodności, INT8, benchmark | `torch.onnx.export`, `onnxruntime`, `quantize_static` |
| 21.01 | API, Docker, testy, raport | FastAPI, `docker compose`, `pytest` |

## Decyzje upraszczające

- Model: **ResNet-18** jak w laboratorium 9. Dobrze się kwantyzuje statycznie i jest mały (ok. 45 MB FP32, ok. 11 MB INT8).
- Ścieżka webowa (FastAPI w Dockerze), bez urządzeń wbudowanych i aplikacji mobilnej.
- Trening w Google Colab (GPU T4), benchmark na laptopie (CPU).
- Log eksperymentów w jednym pliku CSV zamiast MLflow.

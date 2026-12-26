# Plan pracy

Zasada: najprostsze rozwiązanie, które spełnia wymagania. Kod uczenia wzorujemy na laboratoriach, głównie na lab 9 (transfer learning z ResNet-18, funkcja `train_model`).

Styl kodu: proste funkcje bez własnych klas, jeden plik na etap, wspólne stałe w `src/config.py`. Każdy plik zaczyna się jednym wieloliniowym komentarzem po polsku, który opisuje, co robi plik; w środku kodu nie ma komentarzy.

## Pliki i szacowany rozmiar

| Plik | Do czego | Wymaganie | Linie | Stan |
|---|---|---|---|---|
| `tools/check_dataset.py` | sprawdzenie kopii zbioru, liczności podziałów | 1. Dane | ~55 | gotowe |
| `notebooks/01_eda.ipynb` | rozkład klas, przykłady, rozdzielczości, duplikaty | 1. Dane | 96 | gotowe |
| `src/config.py` | ścieżki, ziarno, ustawienia podziału | wspólne | 23 | gotowe |
| `src/data.py` | pliki podziałów, nasz podział train/val; `Dataset` i transformacje dojdą przy uczeniu | 1. Dane | 124 | podział gotowy |
| `src/train.py` | zamrożony szkielet i fine-tuning, zapis wag, krzywe uczenia, log CSV | 2. Transfer learning | ~150 | |
| `src/baseline.py` | klasa większościowa, ResNet-18 bez pretrenowania, cechy + SVM | 2. Baseline | ~60 | |
| `src/evaluate.py` | macro-F1, accuracy, top-5, macierz pomyłek, próg `unknown`, 10 najgorszych przykładów | 2. i kategoria A | ~130 | |
| `src/export_onnx.py` | `torch.onnx.export` z dynamicznym batchem, `onnx.checker`, `model_info.json` | 3. ONNX | ~50 | |
| `src/check_onnx.py` | zgodność PyTorch ↔ ONNX Runtime na całym teście | 4. Zgodność | ~70 | |
| `src/quantize.py` | INT8 statyczna (300 zdjęć kalibracyjnych) i dynamiczna | 6. Kwantyzacja | ~80 | |
| `src/benchmark.py` | czasy CPU: PyTorch, ORT FP32, ORT INT8; batch 1 i 8 | 5. Benchmark | ~110 | |
| `api/preprocess.py` | preprocessing w NumPy i Pillow | 7. API | ~50 | gotowe |
| `api/main.py` | `/predict`, `/health`, `/model-info`, walidacja wejścia | 7. API | ~120 | gotowe |
| `docker/Dockerfile`, `docker-compose.yml` | obraz tylko z onnxruntime | 8. Docker | ~35 | gotowe |
| `tools/predict.sh` | wysyła zdjęcie do API | 7. API | ~15 | gotowe |
| `tests/` | podział danych, zgodność ONNX, preprocessing, `/predict` na 3 zdjęciach | 9. Testy | ~150 | podział gotowy |
| **Razem** | | | **~1 250** | |

Do tego raport (6–10 stron), dziennik decyzji (min. 8 wpisów), log eksperymentów (CSV) i analiza błędów.

## Kolejność pracy

| Termin | Krok | Czego się nauczyć |
|---|---|---|
| 22.12 | deklaracja, repozytorium, EDA | pandas, wykresy, wycieki danych |
| 07.01 | baseline'y, dwie strategie uczenia, wyniki na teście | lab 9: `requires_grad`, `StepLR`, macro-F1 |
| 14.01 | ONNX, test zgodności, INT8, benchmark | `torch.onnx.export`, `onnxruntime`, `quantize_static` |
| 21.01 | API z prawdziwym modelem, testy, raport | FastAPI, `docker compose`, `pytest` |

## Uproszczenia

- Model: **ResNet-18** z lab 9; dobrze znosi statyczną kwantyzację INT8.
- Ścieżka webowa (FastAPI w Dockerze), bez embedded i aplikacji mobilnej.
- Uczenie w Google Colab (GPU T4), benchmark na CPU laptopa.
- Log eksperymentów w jednym pliku CSV zamiast MLflow.

## Na co uważać

- **Podział train/val**: zdjęcia tego samego produktu z tego samego sklepu mogą trafić i do train, i do val, co zawyża wynik walidacji. Przed podziałem grupujemy prawie identyczne zdjęcia (hash percepcyjny) i dzielimy całe grupy.
- **Baseline z lab 9**: cechy z zamrożonego ResNet-18 + liniowy SVM; porównanie z wynikiem SVM z publikacji (85,0%).
- **Metryki dla grup ogólnych**: macierz pomyłek 81×81 jest nieczytelna, więc pokazujemy też macierz dla 43 grup i listę najczęściej mylonych par klas.
- **Kwantyzacja**: `quant_pre_process`, potem `quantize_static` per-channel w formacie QDQ. `quantize_dynamic` na sieci konwolucyjnej może nie przyspieszyć; wystarczy to opisać.
- **Obrona**: folder `samples/` z kilkoma zdjęciami testowymi i własnymi, w tym jednym, które powinno dać `unknown`. Polskie produkty w opakowaniach nie należą do 81 klas.

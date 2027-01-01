# Plan pracy

Zasada: najprostsze rozwiązanie, które spełnia wymagania. Kod uczenia jest wzorowany na laboratoriach, głównie na lab 9 (transfer learning z ResNet-18, funkcja `train_model`).

Styl kodu: proste funkcje i tylko dwie małe klasy, których wymagają biblioteki (`Dataset` i `CalibrationDataReader`), jeden plik na etap, wspólne stałe w `src/config.py`. Każdy plik zaczyna się jednym wieloliniowym komentarzem po polsku, który opisuje, co robi plik; w środku kodu nie ma komentarzy.

## Pliki i wymagania

Linie liczone razem z opisem na początku pliku. Wszystkie etapy są gotowe.

| Plik | Do czego | Wymaganie | Linie |
|---|---|---|---|
| `tools/check_dataset.py` | sprawdzenie kopii zbioru i liczności podziałów | 1. Dane | 52 |
| `notebooks/01_eda.ipynb` | rozkład klas, przykłady, rozmiary, duplikaty, wynik referencyjny | 1. Dane | – |
| `src/config.py` | ścieżki, ziarno, wspólne ustawienia | wspólne | 41 |
| `src/data.py` | własny podział train/val | 1. Dane | 124 |
| `src/images.py` | wczytanie zdjęć, transformacje, `DataLoader` | 1. Dane | 81 |
| `src/model.py` | ResNet-18 w trzech strategiach, predykcja | 2. Transfer learning | 52 |
| `src/train.py` | uczenie, krzywe uczenia, log CSV | 2. Transfer learning | 129 |
| `src/baseline.py` | klasa większościowa, cechy ImageNet + SVM | 2. Baseline | 70 |
| `src/metrics.py` | accuracy, macro-F1, top-5, softmax | 2. i 6. | 38 |
| `src/crossval.py` | walidacja krzyżowa po scenach, próg `unknown` | kategoria A | 109 |
| `src/evaluate.py` | ocena na teście, 10 najgorszych przykładów | 2. i kategoria A | 171 |
| `src/plots.py` | krzywe uczenia, macierz pomyłek, zdjęcia błędów | 2. i kategoria A | 67 |
| `src/export_onnx.py` | eksport z dynamicznym batchem, `onnx.checker` | 3. ONNX | 73 |
| `src/runtime.py` | sesja ONNX Runtime na CPU | 4., 5. i 6. | 27 |
| `src/check_onnx.py` | zgodność PyTorch ↔ ONNX Runtime na całym teście | 4. Zgodność | 70 |
| `src/benchmark.py` | czasy CPU, batch 1 i 8 | 5. Benchmark | 102 |
| `src/quantize.py` | INT8 statyczna (300 zdjęć) i dynamiczna | 6. Kwantyzacja | 103 |
| `api/preprocess.py` | preprocessing w NumPy i Pillow | 7. API | 44 |
| `api/main.py` | `/predict`, `/health`, `/model-info` | 7. API | 146 |
| `api/index.html` | strona: wybór zdjęcia i odpowiedź modelu | 7. API | 136 |
| `tools/check_rotation.py` | accuracy na zdjęciach obróconych o 90° | 7. API | 40 |
| `tools/check_results.py` | accuracy modeli ONNX liczona od nowa, bez PyTorch | 9. Testy | 43 |
| `docker/Dockerfile`, `docker-compose.yml` | obraz tylko z onnxruntime | 8. Docker | 36 |
| `tests/` | podział danych, ONNX, preprocessing, API | 9. Testy | 241 |
| `report/`, `ERROR_ANALYSIS.md` | raport i analiza błędów | 10. Raport | – |
| **Razem** | | | **1995** |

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
- Uczenie i benchmark na laptopie; kod działa też w Google Colab (`cuda`).
- Log eksperymentów w jednym pliku CSV zamiast MLflow.

## Na co uważać

- **Podział train/val**: zdjęcia tego samego produktu z tego samego sklepu mogą trafić i do train, i do val, co zawyża wynik walidacji. Przed podziałem grupuję prawie identyczne zdjęcia (hash percepcyjny) i dzielę całe grupy.
- **Baseline z lab 9**: cechy z ImageNet + liniowy SVM; w publikacji taki SVM na cechach DenseNet-169 ma 72,5%, mój na cechach ResNet-18 70,7%.
- **Metryki dla grup ogólnych**: macierz pomyłek 81×81 jest nieczytelna, więc pokazuję też macierz dla 43 grup i listę najczęściej mylonych par klas.
- **Kwantyzacja**: `quant_pre_process`, potem `quantize_static` per-channel w formacie QDQ. `quantize_dynamic` na sieci konwolucyjnej przyspieszyła mniej niż statyczna.
- **Obrona**: folder `samples/` z trzema zdjęciami testowymi i jednym spoza zbioru, które powinno dać `unknown`. Polskie produkty w opakowaniach nie należą do 81 klas.

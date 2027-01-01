# Jak sprawdzić projekt

Kroki 1–3 wymagają tylko Dockera. Krok 4 wymaga Pythona 3.12, a krok 5 także PyTorch.

## 1. Uruchomienie

```bash
git clone https://github.com/dawidolko/GroceryLens-Classifier-ONNX.git
cd GroceryLens-Classifier-ONNX
docker compose up
```

Projekt działa, gdy w oknie pojawi się `Application startup complete`. Modele są w repozytorium, więc nic nie trzeba uczyć.

## 2. Własne zdjęcie

Na stronie <http://localhost:8000> wybierz plik JPEG, PNG albo WebP. To samo w drugim oknie terminala (w PowerShell zamiast `curl` wpisz `curl.exe`):

```bash
curl http://localhost:8000/health
curl http://localhost:8000/model-info
curl -F "file=@samples/banan.jpg" http://localhost:8000/predict
curl -F "file=@samples/swiatynia.jpg" http://localhost:8000/predict
```

| Zdjęcie | Oczekiwana odpowiedź |
|---|---|
| `samples/banan.jpg` | `Banana`, 0,9997 |
| `samples/papryka.jpg` | `Red-Bell-Pepper`, 0,9985 |
| `samples/sok.jpg` | `Tropicana-Mandarin-Morning`, 0,998 |
| `samples/swiatynia.jpg` (spoza 81 klas) | `unknown`, najlepsza klasa ma tylko 0,5249 |

Model zna 81 produktów ze szwedzkich sklepów. Lista jest w `/model-info`.

## 3. Błędne dane i zawartość obrazu

```bash
curl -F "file=@README.md;type=text/plain" http://localhost:8000/predict   # 415, zły typ pliku
curl -F "file=@README.md;type=image/jpeg" http://localhost:8000/predict   # 400, to nie jest zdjęcie
docker compose exec api python -c "import torch"                         # błąd: w obrazie nie ma PyTorch
docker image ls grocerylens-api                                          # rozmiar obrazu
```

Model FP32 zamiast INT8: `MODEL_VARIANT=fp32 docker compose up`, a w PowerShell najpierw `$env:MODEL_VARIANT="fp32"`.

## 4. Czy wynik 85,6% jest prawdziwy

Skrypt liczy accuracy obu modeli ONNX od nowa na wszystkich 2485 zdjęciach testowych. Trwa około minuty i wymaga tylko bibliotek API.

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r api/requirements.txt
python -m tools.check_results
```

```
Zdjęcia testowe: 2485
fp32: policzone 0.8523, zapisane 0.8523
int8: policzone 0.8559, zapisane 0.8559
```

Na innym procesorze wynik INT8 może się minimalnie różnić, bo biblioteka używa innych instrukcji do liczb całkowitych.

## 5. Testy i pozostałe pomiary

```bash
pip install -r requirements.txt
python -m pytest               # 48 testów
python -m src.check_onnx       # PyTorch i ONNX na całym zbiorze testowym
python -m src.benchmark        # czasy na tym komputerze
```

Benchmark mierzy trzy wymagane wersje: PyTorch, ONNX FP32 i ONNX INT8. Dodatkową wersję dynamiczną doliczy, gdy wcześniej uruchomisz `python -m src.quantize`.

Dwa ostatnie skrypty nadpisują pliki w `results/`. Poprzednie wartości pokaże `git diff results`, a przywróci `git checkout results`.

Te same testy, Docker i skrypty startowe uruchamiają się na czystych maszynach po każdej zmianie: [GitHub Actions](https://github.com/dawidolko/GroceryLens-Classifier-ONNX/actions).

## Gdzie jest które wymaganie

| Wymaganie | Kod | Wynik |
|---|---|---|
| Dane, podział, EDA | `src/data.py`, `notebooks/01_eda.ipynb` | `data/splits/` |
| Baseline i dwie strategie: zamrożony backbone i fine-tuning | `src/baseline.py`, `src/train.py` | `results/baselines.csv`, `results/strategies.csv`, `results/learning_curves.png` |
| Próg `unknown`, macierz pomyłek | `src/crossval.py`, `src/evaluate.py` | `results/thresholds.csv`, `results/confusion_groups.png` |
| Eksport do ONNX, Netron | `src/export_onnx.py` | `models/grocerylens_fp32.onnx`, `docs/assets/netron.png` |
| Zgodność PyTorch i ONNX | `src/check_onnx.py` | `results/onnx_agreement.json` |
| Benchmark CPU | `src/benchmark.py` | `results/benchmark.csv`, `results/machine.json` |
| Kwantyzacja INT8 | `src/quantize.py` | `models/grocerylens_int8.onnx`, `results/quantization.csv` |
| API i preprocessing bez PyTorch | `api/main.py`, `api/preprocess.py` | `tests/test_api.py`, `tests/test_preprocess.py` |
| Docker | `docker/Dockerfile`, `docker-compose.yml` | krok 1 |
| Testy | `tests/` | krok 5 |
| Log eksperymentów | `src/train.py` | `results/experiments.csv` |
| Raport, decyzje, błędy, użycie AI | `docs/` | `docs/report/`, `DECISIONS.md`, `ERROR_ANALYSIS.md`, `AI_USAGE.md` |

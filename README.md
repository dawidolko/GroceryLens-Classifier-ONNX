<p align="center">
  <a href="https://github.com/dawidolko/GroceryLens-Classifier-ONNX"><img src="docs/readme/banner.webp" alt="Baner GroceryLens: osiem zdjęć produktów ze zbioru danych, od bananów po karton mleka" width="100%"></a>
</p>

<p align="center">
  <img src="docs/assets/logo.svg" width="120" alt="Logo GroceryLens">
</p>

<h1 align="center">GroceryLens</h1>

<p align="center">
  Rozpoznawanie produktów spożywczych ze zdjęcia z telefonu<br>
  PyTorch → ONNX → INT8 → FastAPI w Dockerze
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-transfer%20learning-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/ONNX%20Runtime-FP32%20%7C%20INT8-005CED?logo=onnx&logoColor=white" alt="ONNX Runtime">
  <img src="https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Docker-compose-2496ED?logo=docker&logoColor=white" alt="Docker">
</p>

Model rozpoznaje owoce, warzywa i produkty w opakowaniach na zdjęciu zrobionym telefonem w sklepie. Uczę go metodą transfer learning w PyTorch, eksportuję do ONNX, kwantyzuję do INT8 i udostępniam przez API w FastAPI. Obraz Dockera zawiera tylko ONNX Runtime, bez PyTorch. Zdjęcie, które nie pasuje do żadnego znanego produktu, dostaje odpowiedź `unknown`.

Projekt zaliczeniowy z przedmiotu **Analiza i przetwarzanie obrazów (AiPO), 2026/2027**, Uniwersytet Rzeszowski.

<table>
  <tr>
    <td align="center"><img src="data/GroceryStoreDataset/train/Fruit/Banana/Banana_001.jpg" width="140" alt="Banany"><br><sub>Banana</sub></td>
    <td align="center"><img src="data/GroceryStoreDataset/train/Fruit/Apple/Granny-Smith/Granny-Smith_001.jpg" width="140" alt="Jabłka Granny Smith"><br><sub>Granny Smith</sub></td>
    <td align="center"><img src="data/GroceryStoreDataset/train/Fruit/Lemon/Lemon_001.jpg" width="140" alt="Cytryny"><br><sub>Lemon</sub></td>
    <td align="center"><img src="data/GroceryStoreDataset/train/Vegetables/Tomato/Vine-Tomato/Vine-Tomato_001.jpg" width="140" alt="Pomidory na gałązce"><br><sub>Vine tomato</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="data/GroceryStoreDataset/train/Vegetables/Pepper/Green-Bell-Pepper/Green-Bell-Pepper_001.jpg" width="140" alt="Zielona papryka"><br><sub>Green bell pepper</sub></td>
    <td align="center"><img src="data/GroceryStoreDataset/train/Vegetables/Onion/Yellow-Onion/Yellow-Onion_001.jpg" width="140" alt="Żółta cebula"><br><sub>Yellow onion</sub></td>
    <td align="center"><img src="data/GroceryStoreDataset/train/Packages/Milk/Arla-Standard-Milk/Arla-Standard-Milk_001.jpg" width="140" alt="Mleko Arla"><br><sub>Arla standard milk</sub></td>
    <td align="center"><img src="data/GroceryStoreDataset/train/Packages/Oatghurt/Oatly-Natural-Oatghurt/Oatly-Natural-Oatghurt_001.jpg" width="140" alt="Jogurt owsiany Oatly"><br><sub>Oatly oatghurt</sub></td>
  </tr>
</table>

| | |
|---|---|
| Kategoria | **A. Klasyfikacja obrazów** |
| Zbiór | **A9 – Grocery Store Dataset** ([data/GroceryStoreDataset](data/GroceryStoreDataset)) |
| Klasy | 81 klas szczegółowych w 43 grupach ogólnych (owoce, warzywa, opakowania) |
| Zdjęcia | 5 421: train 2 640 · val 296 · test 2 485 (348×348 px, część 348×464) |
| Licencja zbioru | MIT, © 2019 Marcus Klasson |
| Główne metryki | macro-F1, accuracy |
| Wynik referencyjny | 84,0% accuracy, DenseNet-169 po fine-tuningu, oficjalny test ([publikacja](https://arxiv.org/abs/1901.00711), tabela 3) |
| Mój wynik | **85,2% accuracy** (95% przedział: 83,7–86,6%), macro-F1 0,867, ResNet-18 po fine-tuningu |
| Stan | gotowy, przed obroną |
| Raport | [PDF](docs/report/2026_AiPO_Raport_Dawid_Olko.pdf), 10 stron |

## Zbiór danych

Zdjęcia zrobiono telefonem w 18 sklepach spożywczych, z różnych odległości i pod różnymi kątami, często z innymi produktami w tle albo z produktem trzymanym w ręce. Zbiór jest w repozytorium w [data/GroceryStoreDataset](data/GroceryStoreDataset), więc nic nie trzeba pobierać.

Autorzy podzielili zbiór tak, że wszystkie zdjęcia danej klasy z jednego sklepu są albo w train, albo w test. Zbiór testowy pokazuje więc produkty w sklepach, których model dla tej klasy nie widział. Co utrudnia zadanie:

- oficjalny zbiór walidacyjny obejmuje tylko 60 z 81 klas (3–6 zdjęć na klasę), dlatego walidację wydzielam ze zbioru treningowego;
- klasy są niezbalansowane: od 16 do 70 zdjęć treningowych na klasę;
- w train są zdjęcia zrobione niemal w tej samej chwili, więc przy podziale trzymam je razem;
- część produktów w opakowaniach (np. odmiany mleka Arla) różni się tylko napisem na prawie identycznym kartonie.

Mój podział: 2 494 zdjęcia w train, 442 w val (wszystkie 81 klas) i oficjalny test. Listy są w [data/splits](data/splits), a analiza danych w [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb). Szczegóły: [docs/dataset.md](docs/dataset.md).

## Wyniki

Oficjalny zbiór testowy, 2 485 zdjęć ze sklepów, których model dla danej klasy nie widział:

| Model | Accuracy | Macro-F1 | Top-5 |
|---|---|---|---|
| zawsze najczęstsza klasa | 2,7% | 0,001 | 7,9% |
| SVM na cechach z ImageNet | 70,7% | 0,696 | 92,2% |
| ResNet-18 od zera | 63,7% | 0,641 | 93,6% |
| ResNet-18, ostatnia warstwa | 73,7% | 0,724 | 96,4% |
| **ResNet-18, fine-tuning** | **85,2%** | **0,867** | **98,6%** |

![Krzywe uczenia trzech strategii](results/learning_curves.png)

**Dlaczego nie ufam zwykłej walidacji.** Na zbiorze walidacyjnym model ma 98,6% accuracy, ale te zdjęcia pochodzą z tych samych sklepów co treningowe. W walidacji krzyżowej, w której cała scena (ta sama półka i światło) trafia do jednej części, wynik to 85,9% ± 2,4 punktu procentowego, czyli prawie tyle, co na teście.

**Odpowiedź `unknown`.** Próg 0,96 pochodzi z tej samej walidacji krzyżowej. Na teście model odpowiada na 64,7% zdjęć i ma wtedy rację w 96,6% przypadków. Próg zatrzymuje 85% błędów, ale odrzuca też 26,7% dobrych odpowiedzi.

**Gdzie się myli.** Najczęściej między odmianami tego samego owocu: 47 z 68 satsum rozpoznaje jako pomarańcze, 22 z 64 jabłek Royal Gala jako Pink Lady. Pełna lista jest w [results/confused_pairs.csv](results/confused_pairs.csv), a dla 43 grup ogólnych accuracy wynosi 88,8%. Dziesięć najgorszych przykładów z komentarzem i dziesięć problemów z pracy nad projektem: [docs/ERROR_ANALYSIS.md](docs/ERROR_ANALYSIS.md).

| Wersja modelu | Rozmiar | Accuracy | Czas 1 zdjęcia (mediana) |
|---|---|---|---|
| PyTorch | 44,9 MB | 85,2% | 7,6 ms |
| ONNX Runtime FP32 | 44,9 MB | 85,2% | 12,5 ms |
| **ONNX Runtime INT8** | **11,4 MB** | **85,6%** | **3,3 ms** |

Czasy: Apple M3 Pro, 4 wątki, 200 pomiarów po 20 rozgrzewkowych. PyTorch i ONNX Runtime dają te same odpowiedzi dla wszystkich zdjęć testowych.

## Szybki start

Wymagania: Git i Docker (z Docker Compose).

```bash
git clone https://github.com/dawidolko/GroceryLens-Classifier-ONNX.git
cd GroceryLens-Classifier-ONNX
docker compose up
```

To jedno polecenie buduje obraz i uruchamia API z gotowym modelem. Niczego nie trzeba pobierać ani uczyć.

To samo robią skrypty `./start.sh` (macOS, Linux) i `.\start.bat` (Windows), które najpierw sprawdzają, czy Docker działa. Z argumentem `local` uruchamiają API bez Dockera, w środowisku `.venv` (Python 3.12 lub nowszy). Na Windows i macOS najpierw włącz Docker Desktop: gdy Docker nie działa, skrypt to napisze i się zatrzyma. API wyłącza Ctrl+C.

Potem otwórz <http://localhost:8000>. Kliknij przykład albo dodaj własne zdjęcie. Strona pokaże trzy kroki: zdjęcie, wycinek, który dostaje model, i odpowiedź z progiem oraz trzema najlepszymi klasami. Lista 81 produktów jest na dole. Dokumentacja API jest pod <http://localhost:8000/docs>.

![Strona GroceryLens: zdjęcie bananów, wycinek dla modelu i odpowiedź Banana](docs/assets/strona.png)

To samo z wiersza poleceń:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/model-info
curl -F "file=@data/GroceryStoreDataset/test/Fruit/Banana/Banana_001.jpg" http://localhost:8000/predict
```

Odpowiedź `/predict` zawiera:

| Pole | Znaczenie |
|---|---|
| `label` | najbardziej prawdopodobna klasa albo `unknown`, gdy pewność jest poniżej progu |
| `unknown_threshold` | próg pewności wybrany w walidacji krzyżowej |
| `top_k` | lista `{"class", "probability"}` z najbardziej prawdopodobnymi klasami |

Zły typ pliku zwraca 415, uszkodzony obraz 400, a plik większy niż 10 MB 413. Zdjęcie, które telefon zapisał bokiem, API najpierw obraca według informacji z EXIF: bez tego accuracy spada z 85,6% do 76,1% ([results/rotation.csv](results/rotation.csv)).

Ustawienia przez zmienne środowiskowe, np. `MODEL_VARIANT=fp32 docker compose up`:

| Zmienna | Domyślnie | Znaczenie |
|---|---|---|
| `MODEL_VARIANT` | `int8` | który model wczytać: `fp32` albo `int8` |
| `TOP_K` | `3` | liczba klas w odpowiedzi |
| `MAX_UPLOAD_MB` | `10` | największy przyjmowany plik |
| `ORT_THREADS` | `2` | liczba wątków ONNX Runtime |

Jak sprawdzić działanie i wyniki krok po kroku: [docs/SPRAWDZENIE.md](docs/SPRAWDZENIE.md). Wytrenowane modele są w [models](models), a zdjęcia do sprawdzenia API w [samples](samples).

## Praca nad kodem

Zalecany Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python tools/check_dataset.py          # sprawdzenie kopii zbioru i liczności podziałów
python -m src.data                     # podział train/val/test do data/splits
python -m pytest                       # testy
uvicorn api.main:app --reload          # API bez Dockera
tools/predict.sh sciezka/do/zdjecia.jpg
```

Uczenie i ONNX, po kolei:

```bash
python -m src.baseline
python -m src.train --strategy frozen --lr 0.01
python -m src.train --strategy finetune --lr 0.01
python -m src.train --strategy scratch --lr 0.01 --epochs 40 --step 15
python -m src.crossval
python -m src.evaluate
python -m src.export_onnx
python -m src.check_onnx
python -m src.quantize
python -m src.benchmark
python -m tools.check_rotation
python -m tools.check_results          # przelicza accuracy z gotowych modeli, bez PyTorch
```

Model uczyłem na MacBooku z układem M3 Pro (`mps`); fine-tuning trwał około 4,5 minuty. Skrypt sam wybiera `cuda`, `mps` albo procesor. Analiza danych jest w `notebooks/01_eda.ipynb`.

## Etapy projektu

- [x] Dane: podział train/val ze stałym ziarnem, EDA (rozkład klas, duplikaty, wycieki między podziałami)
- [x] Baseline'y: zawsze najczęstsza klasa (klasa większościowa), SVM na cechach z ImageNet i ta sama sieć uczona od zera
- [x] Transfer learning: uczenie tylko ostatniej warstwy (zamrożony backbone) i fine-tuning całej sieci, krzywe uczenia, macro-F1 i accuracy na teście
- [x] Odrzucanie `unknown`: próg pewności z walidacji krzyżowej, [macierz pomyłek](results/confusion_groups.png)
- [x] Eksport do ONNX z dynamicznym batchem, `onnx.checker`, [zrzut z Netron](docs/assets/netron.png)
- [x] Zgodność PyTorch ↔ ONNX Runtime na całym zbiorze testowym
- [x] Kwantyzacja INT8: statyczna (kalibracja na zdjęciach z train) i dynamiczna, metryki przed i po
- [x] Benchmark CPU: PyTorch, ORT FP32, ORT INT8; batch 1 i 8; mediana i p95
- [x] API: `POST /predict` (top-k klas albo `unknown`), `GET /health`, `GET /model-info`; preprocessing w NumPy i Pillow
- [x] Strona pod adresem głównym: wybór zdjęcia i odpowiedź modelu, jeden plik HTML bez bibliotek
- [x] Docker: `docker compose up`, obraz tylko z onnxruntime: 545 MB na dysku, 158 MB po kompresji
- [x] Testy: 48 w pytest; po każdej zmianie w `main` testy, Docker i skrypty startowe (Linux, macOS, Windows) uruchamiają się też na czystej maszynie ([GitHub Actions](https://github.com/dawidolko/GroceryLens-Classifier-ONNX/actions))
- [x] Raport, dziennik decyzji, log eksperymentów, analiza błędów, deklaracja użycia AI

## Struktura repozytorium

```
api/             aplikacja FastAPI, strona i preprocessing bez PyTorch
data/            Grocery Store Dataset (kopia, MIT) i podział na train, val i test w splits/
docker/          Dockerfile (docker-compose.yml jest w katalogu głównym)
docs/            raport, opis zbioru, decyzje, analiza błędów, użycie AI, prezentacje
models/          checkpoint PyTorch, modele ONNX, model_info.json
notebooks/       notebook z analizą danych
results/         log eksperymentów, metryki, wykresy i wyniki benchmarku
samples/         zdjęcia do sprawdzenia API
src/             skrypty uczenia, eksportu, kwantyzacji i benchmarku
tests/           pytest: zgodność ONNX, preprocessing, /predict
tools/           skrypty pomocnicze (sprawdzenie zbioru, przykładowe zapytanie)
start.sh / .bat  uruchomienie jednym poleceniem (Docker albo lokalne .venv)
```

## Dokumentacja

- [Nauka projektu od zera, 10 lekcji](docs/NAUKA.md)
- [Jak sprawdzić projekt](docs/SPRAWDZENIE.md)
- [Opis zbioru danych](docs/dataset.md)
- [Plan pracy](docs/plan.md)
- [Raport](docs/report/2026_AiPO_Raport_Dawid_Olko.pdf)
- [Dziennik decyzji](docs/DECISIONS.md)
- [Analiza błędów](docs/ERROR_ANALYSIS.md)
- [Użycie AI](docs/AI_USAGE.md)
- [Prezentacje](docs/presentations)
- [Wiki: projekt krok po kroku](https://github.com/dawidolko/GroceryLens-Classifier-ONNX/wiki)

## Harmonogram

| Termin | Etap |
|---|---|
| 22.12.2026 | deklaracja zbioru i link do repozytorium |
| 07.01.2027 | checkpoint 1: wytrenowany model PyTorch, metryki, raport z uczenia |
| 14.01.2027 | checkpoint 2: eksport do ONNX, test zgodności, model INT8, benchmark |
| 21.01.2027 | gotowy projekt |

## Licencja

Zbiór danych: MIT, © 2019 Marcus Klasson ([data/GroceryStoreDataset/LICENSE](data/GroceryStoreDataset/LICENSE)).

## Autor

Projekt wykonał **[Dawid Olko (dawidolko)](https://github.com/dawidolko)**

- **Strona** — [dawidolko.pl](https://dawidolko.pl/)
- **LinkedIn** — [@dawidolko](https://www.linkedin.com/in/dawidolko/)

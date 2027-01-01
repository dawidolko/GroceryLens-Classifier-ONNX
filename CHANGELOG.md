# Historia zmian

## Po wydaniu 1.3.0

- Nowe slajdy na 07.01, 14.01 i obronę: większy tekst, fonty IBM Plex w `docs/presentations/fonts/`, wykresy rysowane na slajdach i schemat sieci zamiast zrzutu z programu Netron.
- Jednolite nazwy trzech sposobów uczenia: ostatnia warstwa, fine-tuning, od zera. Wyniki bez zmian.
- Rysunki w raporcie w tym samym stylu co slajdy.
- Raport: macierz pomyłek i miejsce zrzutu z programu Netron; nazwa „zamrożony backbone” z wymagań przy uczeniu ostatniej warstwy.
- `src/benchmark.py` działa od razu po sklonowaniu: pomija wersję INT8 dynamiczną, gdy nie ma jej pliku.
- Strona tytułowa raportu: aktualny wydział i rok studiów.
- `docs/NAUKA.md`: cały projekt od zera w 10 lekcjach, z przykładami liczonymi na kartce, ćwiczeniami i pytaniami.

## 1.3.0 (2027-01-01)

- Strona pokazuje trzy kroki: zdjęcie, wycinek, który dostaje model, i odpowiedź z porównaniem do progu. Wycinek zastąpił przerywaną ramkę.
- Całe zdjęcie jest przyciskiem wyboru pliku, a dodane zdjęcia zostają na liście miniatur do odświeżenia strony.
- Lista 81 produktów, które model zna.

## 1.2.1 (2027-01-01)

- `docs/SPRAWDZENIE.md`: jak uruchomić projekt, wysłać własne zdjęcie i sprawdzić wyniki, oraz tabela: wymaganie, kod, wynik.
- `tools/check_results.py` przelicza accuracy obu modeli ONNX na całym zbiorze testowym, tylko z bibliotekami API.
- Nowsze wersje FastAPI, Uvicorn i python-multipart.

## 1.2.0 (2027-01-01)

- Strona pod adresem <http://localhost:8000>: wybór zdjęcia albo przykładu, odpowiedź modelu, trzy najlepsze klasy, próg i ramka z częścią zdjęcia, którą widzi model. Jeden plik `api/index.html` bez bibliotek.
- Obraz Dockera zawiera przykładowe zdjęcia z `samples/`.
- `start.sh` i `start.bat` podają adres strony.

## 1.1.0 (2027-01-01)

- `/predict` obraca zdjęcie według EXIF przed predykcją, więc zdjęcie zapisane przez telefon bokiem dostaje tę samą odpowiedź co proste. Test w `tests/test_api.py`.
- `tools/check_rotation.py` mierzy, ile traci model na obróconych zdjęciach: accuracy INT8 spada z 85,6% do 76,1% (`results/rotation.csv`).
- Raport napisany od nowa: wyjaśnia transfer learning, metryki, próg `unknown`, ONNX, kwantyzację i benchmark, ma wnioski z uczenia, dwa nowe rysunki i tabelę z procesorem i RAM.
- Modele, podział danych i wyniki na teście bez zmian.

## 1.0.1 (2026-12-30)

- Dziesięć problemów z pracy nad projektem i ich rozwiązania w `docs/ERROR_ANALYSIS.md` i w raporcie.
- `start.sh` i `start.bat` sprawdzają, czy Docker działa i czy Python ma wersję 3.12 lub nowszą, i mówią, co zrobić.
- Skrypty startowe uruchamiają się na czystych maszynach z Linuksem, macOS i Windows po każdej zmianie w `main`.

## 1.0.0 (2026-12-30)

### Dodane

- Raport końcowy w `docs/report/` (PDF i DOCX), analiza dziesięciu najgorszych błędów w `docs/ERROR_ANALYSIS.md` i prezentacja na obronę.
- Testy i `docker compose up` na czystej maszynie po każdej zmianie w `main` (`.github/workflows/tests.yml`).
- Wynik referencyjny i uzasadnienie podziału w `notebooks/01_eda.ipynb`.
- Uczenie ResNet-18 w `src/train.py`: uczenie ostatniej warstwy, fine-tuning i uczenie od zera; baseline'y w `src/baseline.py`; log uruchomień w `results/experiments.csv`.
- Ocena na teście w `src/evaluate.py`: przedziały ufności, macierz pomyłek, najczęściej mylone klasy, 10 najgorszych przykładów.
- Walidacja krzyżowa po scenach w `src/crossval.py`; z niej pochodzi próg `unknown` 0,96.
- Wytrenowany model w `models/`: PyTorch, ONNX FP32 i ONNX INT8.
- Test zgodności PyTorch i ONNX Runtime na całym zbiorze testowym, kwantyzacja statyczna i dynamiczna, benchmark na CPU.
- Testy zgodności ONNX, preprocessingu i `/predict`; zdjęcia do sprawdzenia API w `samples/`.
- Podział danych w `src/data.py`: 85/15 osobno w każdej klasie, prawie identyczne zdjęcia w jednej części; listy w `data/splits`, testy w `tests/test_data.py`.
- Analiza danych w `notebooks/01_eda.ipynb`.
- Aplikacja FastAPI z `/predict`, `/health` i `/model-info`; preprocessing w NumPy i Pillow, sprawdzony pod kątem zgodności z transformacją walidacyjną torchvision.
- `docker/Dockerfile` i `docker-compose.yml` z obrazem zawierającym tylko onnxruntime; wariant modelu wybierany przez `MODEL_VARIANT`.
- `tools/check_dataset.py` i `tools/predict.sh`.
- `start.sh` i `start.bat`: uruchomienie jednym poleceniem w Dockerze albo w lokalnym `.venv`.
- Opis zbioru, plan pracy, dziennik decyzji i deklaracja użycia AI w `docs/`.
- Prezentacje na checkpointy 07.01 i 14.01 w `docs/presentations/`.
- Logo projektu w `docs/assets/`.
- Kopia Grocery Store Dataset (MIT) w `data/GroceryStoreDataset`.

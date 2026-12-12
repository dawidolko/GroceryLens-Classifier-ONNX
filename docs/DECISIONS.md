# Dziennik decyzji

Każdy wpis: data, decyzja, rozważone alternatywy, uzasadnienie, odnośnik do eksperymentu.

## 1. Kategoria A: klasyfikacja obrazów (2026-12-12)

- **Alternatywy:** B (detekcja), C (segmentacja), E (wideo).
- **Uzasadnienie:** najprostszy pipeline i metryki, bezpośrednio oparty na laboratorium 9. Detekcja i wideo wymagają postprocessingu i częściowej kwantyzacji.
- **Eksperyment:** brak (decyzja przed rozpoczęciem pracy).

## 2. Zbiór A9 Grocery Store (2026-12-12)

- **Alternatywy:** A13 FMD (materiały, 1 000 zdjęć), A7 ELPV (ogniwa fotowoltaiczne, licencja niekomercyjna), A1 PlantDoc.
- **Uzasadnienie:** licencja MIT, oficjalny podział z publicznymi etykietami testu, wynik referencyjny w publikacji (84,0%), mały rozmiar (128 MB). Produkty łatwo sfotografować na obronie.
- **Eksperyment:** pobranie zbioru i zliczenie zdjęć w podziałach, zob. [dataset.md](dataset.md).

## 3. Kopia zbioru w repozytorium (2026-12-12)

- **Alternatywy:** skrypt pobierający, submoduł git.
- **Uzasadnienie:** 128 MB mieści się w limitach GitHuba, a licencja MIT pozwala na kopię z zachowaniem informacji o autorze. Projekt działa po samym sklonowaniu repozytorium, bez dostępu do zewnętrznego źródła.
- **Eksperyment:** brak.

## 4. Własny podział train/val, oficjalny test bez zmian (2026-12-12)

- **Alternatywy:** oficjalny val (tylko 60 z 81 klas), walidacja krzyżowa.
- **Uzasadnienie:** do doboru hiperparametrów i progu `unknown` potrzebny jest val ze wszystkimi klasami. Test zostaje oficjalny, żeby wynik był porównywalny z publikacją.
- **Eksperyment:** do uzupełnienia po EDA.

## 5. Model bazowy ResNet-18 (2026-12-12)

- **Alternatywy:** MobileNetV3-Large (mniejszy, ale wrażliwszy na kwantyzację statyczną), EfficientNet-B0.
- **Uzasadnienie:** znany z laboratorium 9, prosta kwantyzacja statyczna w ONNX Runtime.
- **Eksperyment:** do uzupełnienia po pierwszym treningu.

## 6. API w FastAPI i Dockerze (2026-12-12)

- **Alternatywy:** Raspberry Pi, aplikacja mobilna.
- **Uzasadnienie:** nie wymaga dodatkowego sprzętu, a prowadzący uruchamia projekt jednym poleceniem `docker compose up`.
- **Eksperyment:** brak.

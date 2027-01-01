# Dziennik decyzji

| # | Data | Decyzja | Alternatywy | Uzasadnienie | Dowód |
|---|---|---|---|---|---|
| 1 | 2026-12-12 | Kategoria A, klasyfikacja obrazów | B, C, E | najprostszy potok i metryki, kontynuacja lab 9 | [plan.md](plan.md) |
| 2 | 2026-12-12 | Zbiór A9 Grocery Store | A13, A7, A1 | licencja MIT, oficjalny podział, opublikowany wynik referencyjny, 128 MB | [dataset.md](dataset.md) |
| 3 | 2026-12-12 | Kopia zbioru w repozytorium | skrypt pobierający | działa od razu po sklonowaniu; MIT pozwala na kopię | `tools/check_dataset.py` |
| 4 | 2026-12-12 | Własny warstwowy podział train/val, oficjalny test bez zmian | oficjalny val | oficjalny val obejmuje tylko 60 z 81 klas | [dataset.md](dataset.md) |
| 5 | 2026-12-12 | Sieć ResNet-18 | MobileNetV3, EfficientNet-B0 | znany z lab 9, prosta statyczna kwantyzacja INT8 | `results/experiments.csv`, `results/quantization.csv` |
| 6 | 2026-12-12 | FastAPI w Dockerze, obraz tylko z onnxruntime | Raspberry Pi, aplikacja mobilna | bez dodatkowego sprzętu, uruchomienie jednym poleceniem | `docker-compose.yml` |
| 7 | 2026-12-26 | Prawie identyczne zdjęcia zawsze w jednej części podziału | losowy podział pojedynczych zdjęć | te same ujęcia w train i val zawyżałyby wynik walidacji | [01_eda.ipynb](../notebooks/01_eda.ipynb), punkt 5 |
| 8 | 2026-12-26 | Próg podobieństwa dHash: 8 bitów z 64 | 6, 10, 12 | przy 8 wszystkie 39 par jest z tej samej klasy, przy 10 już tylko 84 z 94 | [01_eda.ipynb](../notebooks/01_eda.ipynb), punkt 5 |
| 9 | 2026-12-29 | Uczenie na MacBooku (`mps`) | Google Colab z GPU T4 | fine-tuning trwa około 4,5 minuty, bez limitów sesji i wgrywania danych | `results/experiments.csv` |
| 10 | 2026-12-29 | Fine-tuning z lr 0,01 | lr 0,001 i 0,005, uczenie tylko ostatniej warstwy, uczenie od zera | najwyższe macro-F1 na walidacji: 0,985; test nie brał udziału w wyborze | `results/experiments.csv` |
| 11 | 2026-12-29 | Walidacja krzyżowa po scenach (5 części) | tylko zwykła walidacja | zwykła walidacja daje 98,6% accuracy, a test 85,2%, bo val pochodzi z tych samych sklepów co train; po scenach wychodzi 85,9% ± 2,4 pp, czyli blisko testu | `results/crossval_scene.csv` |
| 12 | 2026-12-29 | Próg `unknown` 0,96 z walidacji po scenach (indeks Youdena) | 0,85 ze zwykłej walidacji (najwyżej 5% odrzuconych dobrych) | próg 0,85 obiecywał 5% odrzuconych dobrych odpowiedzi, a na teście odrzucał 14,5%; ten wynik skłonił mnie do zmiany metody, ale wartość progu policzono bez zdjęć testowych; cena: 0,96 odrzuca 26,7% dobrych i zatrzymuje 85% błędów | `results/thresholds.csv` |
| 13 | 2026-12-29 | Zgodność ONNX sprawdzana na prawdopodobieństwach | same logity | 2 z 201 285 logitów leżą blisko zera i przekraczają tolerancję względną, choć różnią się o mniej niż 4e-5; wszystkie prawdopodobieństwa mieszczą się w tolerancji | `results/onnx_agreement.json` |
| 14 | 2026-12-29 | INT8 statyczna jako model domyślny API | FP32, INT8 dynamiczna | 4 razy mniejszy plik, najkrótszy czas i ta sama jakość w granicach błędu pomiaru | `results/quantization.csv`, `results/benchmark.csv` |
| 15 | 2026-12-30 | Testy i `docker compose up` na czystej maszynie po każdej zmianie w `main` | sprawdzanie tylko na własnym laptopie | na obronie projekt uruchamia się na cudzym komputerze; laptop ma już zainstalowane biblioteki i ukryłby brakujący krok | [`.github/workflows/tests.yml`](../.github/workflows/tests.yml) |
| 16 | 2027-01-01 | API obraca zdjęcie według EXIF przed predykcją | zostawić zdjęcie tak, jak jest zapisane | telefon często zapisuje zdjęcie bokiem; zdjęcia testowe obrócone o 90° obniżają accuracy INT8 z 85,6% do 76,1%; w zbiorze żadne zdjęcie nie ma takiej informacji, więc wyniki z testu się nie zmieniają | `results/rotation.csv`, `tests/test_api.py` |
| 17 | 2027-01-01 | Prosta strona w API: jeden plik HTML bez bibliotek | sama dokumentacja `/docs`, osobna aplikacja w React | na obronie widać od razu zdjęcie, odpowiedź i próg; jeden plik nie wymaga budowania ani drugiego kontenera | `api/index.html`, `tests/test_api.py` |

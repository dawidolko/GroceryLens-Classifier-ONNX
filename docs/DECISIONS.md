# Dziennik decyzji

| # | Data | Decyzja | Alternatywy | Uzasadnienie | Dowód |
|---|---|---|---|---|---|
| 1 | 2026-12-12 | Kategoria A, klasyfikacja obrazów | B, C, E | najprostszy potok i metryki, kontynuacja lab 9 | – |
| 2 | 2026-12-12 | Zbiór A9 Grocery Store | A13, A7, A1 | licencja MIT, oficjalny podział, opublikowany wynik referencyjny, 128 MB | [dataset.md](dataset.md) |
| 3 | 2026-12-12 | Kopia zbioru w repozytorium | skrypt pobierający | działa od razu po sklonowaniu; MIT pozwala na kopię | `tools/check_dataset.py` |
| 4 | 2026-12-12 | Własny warstwowy podział train/val, oficjalny test bez zmian | oficjalny val | oficjalny val obejmuje tylko 60 z 81 klas | [dataset.md](dataset.md) |
| 5 | 2026-12-12 | Szkielet ResNet-18 | MobileNetV3, EfficientNet-B0 | znany z lab 9, prosta statyczna kwantyzacja INT8 | pierwsze uczenie |
| 6 | 2026-12-12 | FastAPI w Dockerze, obraz tylko z onnxruntime | Raspberry Pi, aplikacja mobilna | bez dodatkowego sprzętu, uruchomienie jednym poleceniem | `docker-compose.yml` |
| 7 | 2026-12-26 | Prawie identyczne zdjęcia zawsze w jednej części podziału | losowy podział pojedynczych zdjęć | te same ujęcia w train i val zawyżałyby wynik walidacji | [01_eda.ipynb](../notebooks/01_eda.ipynb), punkt 5 |
| 8 | 2026-12-26 | Próg podobieństwa dHash: 8 bitów z 64 | 6, 10, 12 | przy 8 wszystkie 39 par jest z tej samej klasy, przy 10 już tylko 84 z 94 | [01_eda.ipynb](../notebooks/01_eda.ipynb), punkt 5 |

# Użycie AI

| Narzędzie | Do czego |
|---|---|
| Claude | przygotowanie repozytorium, dokumentacja, kod API, podział danych (`src/data.py`), testy podziału, notebook z analizą danych oraz pomoc przy skryptach uczenia, eksportu, kwantyzacji i benchmarku (`src/`) i ich testach |

Cały kod i tekst przygotowany z pomocą AI przejrzałem i rozumiem.

## Gdzie AI się pomyliło

AI wpisało do dokumentacji 42 grupy ogólne i 5 125 zdjęć (liczbę z publikacji). Skrypt `tools/check_dataset.py`, który liczy pliki z list podziałów, pokazał 43 grupy i 5 421 zdjęć: publikacja nie uwzględnia zbioru walidacyjnego dodanego później. Dokumentację poprawiono według wyniku skryptu.

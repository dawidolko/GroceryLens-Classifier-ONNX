# Użycie AI

| Narzędzie | Do czego |
|---|---|
| Claude | przygotowanie repozytorium, dokumentacja, kod API i strony, podział danych (`src/data.py`), testy podziału, notebook z analizą danych, pomoc przy skryptach uczenia, eksportu, kwantyzacji i benchmarku (`src/`) i ich testach, tekst i rysunki raportu, szkic analizy błędów i prezentacji |

Cały kod i tekst przygotowany z pomocą AI przejrzałem i rozumiem.

## Gdzie AI się pomyliło

**Liczba zdjęć.** AI wpisało do dokumentacji 42 grupy ogólne i 5 125 zdjęć (liczbę z publikacji). Skrypt `tools/check_dataset.py`, który liczy pliki z list podziałów, pokazał 43 grupy i 5 421 zdjęć: publikacja nie uwzględnia zbioru walidacyjnego dodanego później. Dokumentację poprawiono według wyniku skryptu.

**Próg `unknown`.** AI wybrało próg 0,85 na zwykłej walidacji i zakładało, że odrzuci on najwyżej 5% dobrych odpowiedzi. Tabela `results/thresholds.csv` pokazała, że na teście odrzuca 14,5%. Przyczyna: walidacja pochodzi z tych samych sklepów co uczenie, więc pewność modelu jest na niej zawyżona. Próg liczę teraz z walidacji krzyżowej po scenach.

**Rozmiar obrazu Dockera.** AI podało 158 MB z `docker image inspect`. Polecenie `docker image ls` pokazało, że to rozmiar skompresowany, a na dysku obraz zajmuje 545 MB.

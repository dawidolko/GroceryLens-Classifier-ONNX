# Analiza błędów

Dziesięć błędów, przy których model był najbardziej pewny siebie. Wybiera je `src/evaluate.py` z 367 pomyłek na zbiorze testowym, a tabela jest w [results/worst_examples.csv](../results/worst_examples.csv).

![Dziesięć najgorszych przykładów](../results/worst_examples.png)

Porównaliśmy te zdjęcia ze zdjęciami treningowymi obu mylonych klas. Przyczyny to nasze przypuszczenia z oglądania zdjęć, nie pomiar.

| # | Zdjęcie | Jest | Model | Dlaczego |
|---|---|---|---|---|
| 1 | `Golden-Delicious_011` | Golden Delicious | Granny Smith | Jabłka są tu zielone, a w train Golden Delicious jest najczęściej żółty lub bladozielony. |
| 2 | `Golden-Delicious_033` | Golden Delicious | Granny Smith | Ta sama półka co w 1. Na jabłkach są ciemne owalne naklejki, które w train częściej ma Granny Smith. |
| 3 | `Orange_030` | Orange | Red Grapefruit | Jasne, żółtopomarańczowe owoce w dużej stercie. Tak wygląda wiele grejpfrutów w train, a pomarańcze są tam zwykle ciemniejsze i w skrzynkach. |
| 4 | `Orange_024` | Orange | Red Grapefruit | Ta sama sterta co w 3, sfotografowana z boku. Z tej odległości nie widać skórki ani wielkości owocu. |
| 5 | `Golden-Delicious_006` | Golden Delicious | Granny Smith | Ta sama półka co w 1. Czerwone jabłka obok występują w train przy obu klasach, więc nie pomagają. |
| 6 | `Lemon_008` | Lemon | Red Grapefruit | Kadr wypełniają żółte owoce w ciepłym świetle. Kształt cytryny widać słabo, a w train na części zdjęć grejpfrutów w tle leżą cytryny. |
| 7 | `Satsumas_036` | Satsumas | Orange | W train około połowy satsum leży obok ciemnych, wzorzystych bibułek, a kolor jest żółtawy. Tu bibułek nie ma, a owoce są mocno pomarańczowe. |
| 8 | `Golden-Delicious_034` | Golden Delicious | Granny Smith | Ta sama półka co w 1, w chłodniejszym świetle, więc jabłka są jeszcze bardziej zielone. |
| 9 | `Orange_038` | Orange | Satsumas | Zbliżenie w żółtym świetle. Bez punktu odniesienia nie widać, że owoce są większe od satsum. |
| 10 | `Satsumas_056` | Satsumas | Orange | Ta sama skrzynka co w 7. |

## Wnioski

1. **To sześć miejsc, a nie dziesięć niezależnych pomyłek.** Zdjęcia 1, 2, 5 i 8 pokazują jedną półkę, 3 i 4 jedną stertę, a 7 i 10 jedną skrzynkę. Gdy model nie radzi sobie z półką, myli się na całej serii zdjęć.
2. **Model patrzy też na otoczenie i światło.** Satsumy kojarzy najpewniej z bibułką, a zielone jabłka z naklejkami. W innym sklepie te wskazówki znikają.
3. **Błędy zostają w podobnych owocach.** Satsuma i pomarańcza różnią się głównie wielkością, której na zdjęciu sterty nie ma z czym porównać. Dla 43 grup ogólnych accuracy rośnie z 85,2% do 88,8%.
4. **Próg `unknown` tych błędów nie zatrzyma.** Wszystkie mają pewność powyżej 0,99, a próg wynosi 0,96. Wysokie prawdopodobieństwo nie oznacza, że model ma rację.
5. **Co by pomogło:** zdjęcia tych owoców z większej liczby sklepów i mocniejsza zmiana kolorów w augmentacji.

## Co poszło nie tak w projekcie

Powyżej są pomyłki modelu. Tu jest dziesięć problemów z samej pracy nad projektem i to, jak je rozwiązaliśmy.

| # | Problem | Rozwiązanie | Gdzie to widać |
|---|---|---|---|
| 1 | Zwykła walidacja dała 98,6%, a test 85,2%. Zdjęcia pochodziły z tych samych sklepów co do nauki. | Walidacja krzyżowa po scenach. Daje 85,9%, czyli prawie tyle co test. | `results/crossval_scene.csv` |
| 2 | Próg `unknown` 0,85 miał odrzucać 5% dobrych odpowiedzi, a na teście odrzucał 14,5%. | Próg 0,96 z walidacji po scenach. | `results/thresholds.csv` |
| 3 | Zły próg wyszedł na jaw dopiero na teście. | Test posłużył tylko do zauważenia problemu. Nowy próg policzono bez niego. | [DECISIONS.md](DECISIONS.md), wpis 12 |
| 4 | Oficjalna walidacja ma tylko 60 z 81 klas. | Własny podział 85/15 osobno w każdej klasie. | `data/splits` |
| 5 | W danych było 39 par prawie identycznych zdjęć. Losowy podział mógłby je rozdzielić. | Takie zdjęcia zawsze trafiają do jednej części. | `notebooks/01_eda.ipynb` |
| 6 | Pierwsze uczenie (zamrożony szkielet, lr 0,001) dało 82,1% na walidacji. | Uczenie całej sieci z lr 0,01: 98,6% na walidacji. | `results/experiments.csv` |
| 7 | Sieć uczona od zera doszła na teście tylko do 63,7%, bo zdjęć jest za mało. | Start z wag ImageNet: 85,2%. | `results/strategies.csv` |
| 8 | W dokumentacji była zła liczba zdjęć: 5 125 zamiast 5 421. | Skrypt, który liczy pliki ze wszystkich list. | `tools/check_dataset.py` |
| 9 | Dwa z 201 285 logitów ONNX nie zmieściły się w tolerancji, bo leżą blisko zera. | Test porównuje prawdopodobieństwa, czyli to, co zwraca API. | `results/onnx_agreement.json` |
| 10 | Podany rozmiar obrazu Dockera, 158 MB, dotyczył wersji skompresowanej. | Podajemy obie liczby: 545 MB na dysku i 158 MB po kompresji. | [AI_USAGE.md](AI_USAGE.md) |

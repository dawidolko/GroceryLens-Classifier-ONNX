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

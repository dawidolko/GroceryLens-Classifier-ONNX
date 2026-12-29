# Przykładowe zdjęcia

Używa ich `tests/test_api.py`; oczekiwane etykiety są w `expected.json`.

| Plik | Co jest na zdjęciu | Skąd |
|---|---|---|
| `banan.jpg` | banany | zbiór testowy, `Fruit/Banana/Banana_010.jpg` |
| `papryka.jpg` | czerwona papryka | zbiór testowy, `Vegetables/Pepper/Red-Bell-Pepper/Red-Bell-Pepper_004.jpg` |
| `sok.jpg` | sok Tropicana | zbiór testowy, `Packages/Juice/Tropicana-Mandarin-Morning/Tropicana-Mandarin-Morning_003.jpg` |
| `swiatynia.jpg` | budynek, czyli zdjęcie spoza 81 klas | [danielbuechele, Flickr](https://www.flickr.com/photos/danielbuechele/6061409035/), CC BY 2.0, kopia z biblioteki scikit-learn |

```bash
tools/predict.sh samples/banan.jpg
```

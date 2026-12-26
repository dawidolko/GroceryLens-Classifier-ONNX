# Opis zbioru: Grocery Store Dataset (A9)

| | |
|---|---|
| Źródło | <https://github.com/marcusklasson/GroceryStoreDataset> |
| Publikacja | M. Klasson, C. Zhang, H. Kjellström, *A Hierarchical Grocery Store Image Dataset with Visual and Semantic Labels*, WACV 2019, [arXiv:1901.00711](https://arxiv.org/abs/1901.00711) |
| Licencja | MIT, © 2019 Marcus Klasson |
| Kopia w repozytorium | [`data/GroceryStoreDataset`](../data/GroceryStoreDataset), 128 MB |
| Zadanie | klasyfikacja obrazów, 81 klas szczegółowych (43 grupy ogólne) |
| Zdjęcia | 5 421 zdjęć z telefonu z 18 sklepów, zapisanych w rozmiarze 348×348 px (463 w 348×464 albo 464×348); publikacja podaje 5 125, bo zbiór walidacyjny dodano później |

Klasy pochodzą z trzech działów: `Fruit`, `Vegetables` i `Packages` (mleko, soki, jogurty). Każda klasa ma też jedno zdjęcie katalogowe i opis produktu w `iconic-images-and-descriptions/`; tych plików nie używamy do uczenia.

Kopię sprawdza `python tools/check_dataset.py`.

## Oficjalny podział

| Podział | Zdjęcia | Klasy | Zdjęć na klasę |
|---|---|---|---|
| train | 2 640 | 81 | 16–70 |
| val | 296 | 60 | 3–6 |
| test | 2 485 | 81 | 10–68 |

- Podział zrobili autorzy, a etykiety testu są publiczne.
- Wszystkie zdjęcia danej klasy z jednego sklepu są albo w train, albo w test, więc test pokazuje produkty sfotografowane w innych sklepach.
- Oficjalny zbiór walidacyjny dodano później i obejmuje tylko 60 z 81 klas.

## Nasz podział

- **test**: oficjalny zbiór testowy bez zmian, używany tylko do końcowej oceny.
- **train / val**: połączone oficjalne train i val (2 936 zdjęć), podzielone 85/15 osobno w każdej klasie, ziarno `42`: 2 494 zdjęcia w train (17–64 na klasę) i 442 w val (3–11 na klasę).
- Prawie identyczne zdjęcia trafiają zawsze do tej samej części. Rozpoznajemy je po skrócie dHash: najwyżej 8 różnych bitów z 64.
- Podział robi `python -m src.data`, a wynik jest zapisany w [`data/splits`](../data/splits).
- Nasz val pochodzi z tych samych sklepów co train, więc wyniki na walidacji będą wyższe niż na teście.

## Wynik referencyjny

Ten sam podział (oficjalny test, 2 485 zdjęć), accuracy dla 81 klas:

| Model | Metoda | Accuracy |
|---|---|---|
| DenseNet-169 | fine-tuning, softmax (tabela 3) | **84,0%** |
| DenseNet-169 | cechy po fine-tuningu + SVM (tabela 1) | 85,0% |
| DenseNet-169 | cechy z ImageNet + SVM (tabela 1) | 72,5% |
| VGG16 | fine-tuning, softmax (tabela 3) | 73,8% |
| AlexNet | fine-tuning, softmax (tabela 3) | 69,3% |

Publikacja podaje tylko accuracy; macro-F1 liczymy sami.

## Pułapki w danych

Sprawdzone w [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb).

1. **Niezbalansowanie klas**: od 16 do 70 zdjęć treningowych na klasę, dlatego główną metryką jest macro-F1.
2. **Podobne klasy**: kilka kartonów Arla, Garant i Oatly różni się tylko napisem.
3. **Prawie identyczne zdjęcia**: w oficjalnych train i val jest 39 par z najwyżej 8 różnymi bitami skrótu dHash, wszystkie z tej samej klasy. Między nimi a testem są 2 takie pary, ale to różne zdjęcia o podobnym kadrze. dHash nie wykrywa zdjęć tego samego produktu zrobionych pod innym kątem.
4. **Niepełny oficjalny val**: opisany wyżej.
5. **Szwedzkie produkty**: tych marek nie ma w Polsce, więc zdjęcie polskiego kartonu mleka powinno dać `unknown` albo odpowiedź z niską pewnością.

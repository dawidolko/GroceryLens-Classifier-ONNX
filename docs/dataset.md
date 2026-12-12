# Karta zbioru: Grocery Store Dataset (A9)

## Podstawowe informacje

| | |
|---|---|
| Źródło | <https://github.com/marcusklasson/GroceryStoreDataset> |
| Publikacja | M. Klasson, C. Zhang, H. Kjellström, *A Hierarchical Grocery Store Image Dataset with Visual and Semantic Labels*, WACV 2019, [arXiv:1901.00711](https://arxiv.org/abs/1901.00711) |
| Licencja | MIT, © 2019 Marcus Klasson |
| Kopia w repozytorium | [`data/GroceryStoreDataset`](../data/GroceryStoreDataset), 128 MB, 5 695 plików |
| Zadanie | klasyfikacja obrazów, 81 klas szczegółowych (42 klasy ogólne) |
| Zdjęcia | 5 125 zdjęć z telefonu (16 Mpx, Android), 18 sklepów, różne odległości i kąty |

Klasy są pogrupowane w trzy działy: owoce (`Fruit`), warzywa (`Vegetables`) i produkty w opakowaniach (`Packages`: mleko, soki, jogurty). Każda klasa ma też jedno zdjęcie katalogowe i opis produktu (`iconic-images-and-descriptions/`). Tych danych nie używamy do uczenia.

## Oficjalny podział

| Zbiór | Zdjęcia | Klasy | Zdjęć na klasę |
|---|---|---|---|
| train | 2 640 | 81 | 16–70 |
| val | 296 | 60 | 3–6 |
| test | 2 485 | 81 | 10–68 |

- Podział przygotowali autorzy i etykiety testu są publiczne.
- Wszystkie zdjęcia danej klasy z danego sklepu trafiły albo do treningu, albo do testu. Test sprawdza więc, jak model radzi sobie z produktem sfotografowanym w innym sklepie.
- Oficjalny zbiór walidacyjny dodano później (2019-11-07). Obejmuje tylko 60 z 81 klas, więc nie nadaje się sam do doboru hiperparametrów ani progu `unknown`.

## Nasz podział (plan)

- **test**: oficjalny zbiór testowy, bez zmian. Używamy go tylko do końcowej oceny, nigdy do doboru parametrów.
- **train i val**: łączymy oficjalny train i val (2 936 zdjęć) i dzielimy je warstwowo (każda klasa w obu częściach) w proporcji 85/15, ze stałym ziarnem `42`.
- Uwaga do raportu: nasz val pochodzi z tych samych sklepów co train, więc wynik na val będzie wyższy niż na teście.

## Wynik referencyjny z literatury

Ten sam podział (oficjalny test, 2 485 zdjęć), metryka: accuracy na 81 klasach.

| Model | Sposób | Accuracy |
|---|---|---|
| DenseNet-169 | fine-tuning, warstwa softmax (Tabela 3) | **84.0%** |
| DenseNet-169 | cechy po fine-tuningu + SVM (Tabela 1) | 85.0% |
| DenseNet-169 | cechy ImageNet bez uczenia sieci + SVM (Tabela 1) | 72.5% |
| VGG16 | fine-tuning, softmax (Tabela 3) | 73.8% |
| AlexNet | fine-tuning, softmax (Tabela 3) | 69.3% |

Autorzy podają tylko accuracy, bez macro-F1. Macro-F1 liczymy sami.

## Pułapki, które sprawdzimy w EDA

1. **Niezbalansowanie klas**: od 16 do 70 zdjęć treningowych na klasę, dlatego główną metryką jest macro-F1.
2. **Bardzo podobne klasy**: kilka produktów Arla, Garant czy Oatly różni się tylko napisem na prawie takim samym kartonie. Tam spodziewamy się większości pomyłek.
3. **Duplikaty i wycieki**: sprawdzimy, czy te same lub prawie te same zdjęcia nie występują w treningu i w teście (hash pliku i hash percepcyjny).
4. **Niepełny oficjalny val**: opisany wyżej.
5. **Produkty ze Szwecji**: opakowania marek szwedzkich nie występują w polskich sklepach. Zdjęcie polskiego mleka powinno dać `unknown` albo najbliższą klasę z niską pewnością.

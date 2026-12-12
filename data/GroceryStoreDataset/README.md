# Grocery Store Dataset (kopia)

Niezmieniona kopia katalogu `dataset/` z
<https://github.com/marcusklasson/GroceryStoreDataset> (commit z 2023-09-08), dołączona, żeby projekt działał bez pobierania danych.

- © 2019 Marcus Klasson, licencja MIT (zob. [LICENSE](LICENSE)).
- Publikacja: M. Klasson, C. Zhang, H. Kjellström, *A Hierarchical Grocery Store Image Dataset with Visual and Semantic Labels*, WACV 2019, [arXiv:1901.00711](https://arxiv.org/abs/1901.00711).

## Zawartość

| Ścieżka | Opis |
|---|---|
| `train/`, `val/`, `test/` | zdjęcia, `<Fruit\|Vegetables\|Packages>/<grupa ogólna>/<klasa>/*.jpg` |
| `train.txt`, `val.txt`, `test.txt` | jedno zdjęcie w wierszu: `ścieżka, id klasy, id grupy ogólnej` |
| `classes.csv` | 81 klas z grupą ogólną, zdjęciem katalogowym i opisem produktu |
| `iconic-images-and-descriptions/` | zdjęcie katalogowe i opis każdej klasy (nieużywane do uczenia) |

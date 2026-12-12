# Grocery Store Dataset (copy)

Unmodified copy of the `dataset/` folder from
<https://github.com/marcusklasson/GroceryStoreDataset> (commit of 2023-09-08), included so the project runs without a download step.

- © 2019 Marcus Klasson, MIT License (see [LICENSE](LICENSE)).
- Paper: M. Klasson, C. Zhang, H. Kjellström, *A Hierarchical Grocery Store Image Dataset with Visual and Semantic Labels*, WACV 2019, [arXiv:1901.00711](https://arxiv.org/abs/1901.00711).

## Contents

| Path | Description |
|---|---|
| `train/`, `val/`, `test/` | natural images, `<Fruit\|Vegetables\|Packages>/<coarse class>/<fine class>/*.jpg` |
| `train.txt`, `val.txt`, `test.txt` | one image per line: `path, fine class id, coarse class id` |
| `classes.csv` | 81 fine classes with their coarse class, iconic image and product description |
| `iconic-images-and-descriptions/` | one catalogue photo and text description per class (not used for training) |

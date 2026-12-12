# Dataset card: Grocery Store Dataset (A9)

| | |
|---|---|
| Source | <https://github.com/marcusklasson/GroceryStoreDataset> |
| Paper | M. Klasson, C. Zhang, H. Kjellström, *A Hierarchical Grocery Store Image Dataset with Visual and Semantic Labels*, WACV 2019, [arXiv:1901.00711](https://arxiv.org/abs/1901.00711) |
| License | MIT, © 2019 Marcus Klasson |
| Copy in this repo | [`data/GroceryStoreDataset`](../data/GroceryStoreDataset), 128 MB |
| Task | image classification, 81 fine classes (43 coarse classes) |
| Images | 5,421 smartphone photos from 18 grocery stores, stored at 348×348 px (463 at 348×464 or 464×348); the paper counts 5,125 because the val set was added later |

Classes come from three sections: `Fruit`, `Vegetables` and `Packages` (milk, juice, yoghurt). Each class also has one catalogue photo and a product description in `iconic-images-and-descriptions/`; these are not used for training.

Check the copy with `python tools/check_dataset.py`.

## Official split

| Split | Images | Classes | Images per class |
|---|---|---|---|
| train | 2,640 | 81 | 16–70 |
| val | 296 | 60 | 3–6 |
| test | 2,485 | 81 | 10–68 |

- The authors made the split and the test labels are public.
- All photos of one class taken in one store are either in train or in test, so the test set shows products photographed in other stores.
- The official validation set was added later and covers only 60 of the 81 classes.

## Our split

- **test**: the official test set, unchanged, used only for the final evaluation.
- **train / val**: official train and val merged (2,936 images) and split 85/15, stratified by class, seed `42`.
- Our val comes from the same stores as train, so validation scores will be higher than test scores.

## Reference result

Same split (official test, 2,485 images), accuracy on 81 classes:

| Model | Method | Accuracy |
|---|---|---|
| DenseNet-169 | fine-tuned, softmax (Table 3) | **84.0%** |
| DenseNet-169 | fine-tuned features + SVM (Table 1) | 85.0% |
| DenseNet-169 | ImageNet features + SVM (Table 1) | 72.5% |
| VGG16 | fine-tuned, softmax (Table 3) | 73.8% |
| AlexNet | fine-tuned, softmax (Table 3) | 69.3% |

The paper reports accuracy only; macro-F1 is computed in this project.

## Pitfalls to check in the EDA

1. **Class imbalance**: 16–70 training images per class, so macro-F1 is the main metric.
2. **Look-alike classes**: several Arla, Garant and Oatly cartons differ only by the label text.
3. **Duplicates and leakage**: identical or near-identical photos across splits (file hash and perceptual hash).
4. **Incomplete official val**: described above.
5. **Swedish products**: these brands are not sold in Poland, so a photo of a Polish milk carton should give `unknown` or a low-confidence answer.

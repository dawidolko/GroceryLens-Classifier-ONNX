"""
Testy podziału danych na prawdziwej kopii zbioru.

Sprawdzają, że żadne zdjęcie nie ginie i nie powtarza się między częściami,
test jest oficjalny, wszystkie klasy są w train i val, prawie identyczne zdjęcia
nie są rozdzielone, a dwa uruchomienia dają ten sam podział, zapisany w data/splits.
"""

import csv

import numpy as np
import pytest

from src.config import DATA_DIR, HASH_DISTANCE, SPLITS_DIR, VAL_SHARE
from src.data import hash_distances, image_hash, make_splits, read_list


@pytest.fixture(scope="module")
def splits():
    return make_splits()


def paths(rows):
    return {path for path, _, _ in rows}


def test_every_image_is_used_once(splits):
    official = paths(read_list("train")) | paths(read_list("val"))
    assert paths(splits["train"]) | paths(splits["val"]) == official
    assert not paths(splits["train"]) & paths(splits["val"])
    assert len(splits["train"]) + len(splits["val"]) == len(official)


def test_test_split_is_the_official_one(splits):
    assert splits["test"] == read_list("test")


def test_every_class_is_in_train_and_val(splits):
    for name in ("train", "val"):
        assert {fine for _, fine, _ in splits[name]} == set(range(81))


def test_val_share_is_close_to_the_plan(splits):
    share = len(splits["val"]) / (len(splits["train"]) + len(splits["val"]))
    assert share == pytest.approx(VAL_SHARE, abs=0.01)


def test_similar_images_are_not_separated(splits):
    rows = splits["train"] + splits["val"]
    distances = hash_distances([image_hash(DATA_DIR / path) for path, _, _ in rows])
    classes = np.array([fine for _, fine, _ in rows])
    in_val = np.array([False] * len(splits["train"]) + [True] * len(splits["val"]))
    similar = distances <= HASH_DISTANCE
    same_class = classes[:, None] == classes[None, :]
    separated = in_val[:, None] != in_val[None, :]
    assert not (similar & same_class & separated).any()


def test_saved_files_match_the_code(splits):
    for name, rows in splits.items():
        with open(SPLITS_DIR / f"{name}.csv", newline="", encoding="utf-8") as handle:
            saved = [(row["path"], int(row["fine"]), int(row["coarse"])) for row in csv.DictReader(handle)]
        assert saved == rows

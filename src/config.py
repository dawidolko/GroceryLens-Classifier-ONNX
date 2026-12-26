"""
Wspólne stałe projektu: ścieżki, ziarno i ustawienia podziału danych.

DATA_DIR        kopia zbioru Grocery Store Dataset
SPLITS_DIR      nasz podział zapisany w plikach CSV
SEED            jedno ziarno dla całego projektu
VAL_SHARE       część zdjęć każdej klasy, która trafia do walidacji
HASH_SIZE       bok skrótu zdjęcia: 8 x 8 = 64 bity
HASH_DISTANCE   największa liczba różnych bitów, przy której dwa zdjęcia
                uznajemy za prawie identyczne; wartość wybrana w notebooks/01_eda.ipynb
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "GroceryStoreDataset"
SPLITS_DIR = ROOT / "data" / "splits"

SEED = 42
VAL_SHARE = 0.15

HASH_SIZE = 8
HASH_DISTANCE = 8

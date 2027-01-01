"""
Wspólne stałe projektu: ścieżki, ziarno, ustawienia podziału danych i uczenia.

DATA_DIR        kopia zbioru Grocery Store Dataset
SPLITS_DIR      podział train/val/test zapisany w plikach CSV
SEED            jedno ziarno dla całego projektu
VAL_SHARE       część zdjęć każdej klasy, która trafia do walidacji
HASH_SIZE       bok skrótu zdjęcia: 8 x 8 = 64 bity
HASH_DISTANCE   największa liczba różnych bitów, przy której dwa zdjęcia
                uznajemy za prawie identyczne; wartość wybrana w notebooks/01_eda.ipynb

MODELS_DIR      wagi PyTorch, modele ONNX i model_info.json
RESULTS_DIR     wykresy, tabele i log eksperymentów
NUM_CLASSES     liczba klas szczegółowych
RESIZE, CROP    krótszy bok po przeskalowaniu i bok wyciętego kwadratu
MEAN, STD       średnia i odchylenie zbioru ImageNet, na którym uczono szkielet
BATCH_SIZE      liczba zdjęć w jednym kroku uczenia
STRATEGIES      trzy sposoby uczenia i ich nazwy w tabelach
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "GroceryStoreDataset"
SPLITS_DIR = ROOT / "data" / "splits"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

SEED = 42
VAL_SHARE = 0.15

HASH_SIZE = 8
HASH_DISTANCE = 8

NUM_CLASSES = 81
RESIZE = 256
CROP = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
BATCH_SIZE = 32
STRATEGIES = {"frozen": "zamrożony szkielet", "finetune": "fine-tuning", "scratch": "bez pretrenowania"}

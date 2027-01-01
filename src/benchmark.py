"""
Czas jednej predykcji na CPU: PyTorch, ONNX Runtime FP32 i ONNX Runtime INT8.

inputs      te same prawdziwe zdjęcia z walidacji dla każdego wariantu, batch 1 i 8
runners     funkcje uruchamiające każdy wariant na gotowym tensorze; INT8 dynamiczna jest
            dodatkowa i nie ma jej w repozytorium, więc bez pliku (tworzy go
            src/quantize.py) jest pomijana
measure     20 przebiegów rozgrzewki, których nie liczymy, potem 200 pomiarów;
            zwraca medianę i p95 w milisekundach
machine     procesor, RAM i wersje bibliotek, bo bez nich czasy nic nie znaczą

Liczba wątków jest ta sama wszędzie i ustawiona jawnie (--threads, domyślnie 4).
Wynik: results/benchmark.csv i results/machine.json.

Użycie: python -m src.benchmark --threads 4
"""

import argparse
import json
import os
import platform
import subprocess
import time

import numpy as np
import onnxruntime
import torch

from src.config import MODELS_DIR, RESULTS_DIR
from src.images import eval_transform, open_split
from src.metrics import save_table
from src.model import load_model
from src.runtime import open_session

WARMUP = 20
REPEATS = 200


def inputs(batch: int) -> np.ndarray:
    dataset = open_split("val", eval_transform)
    return torch.stack([dataset[index][0] for index in range(batch)]).numpy()


def runners(threads: int) -> list[tuple]:
    torch.set_num_threads(threads)
    model = load_model("resnet18_best")

    def run_torch(images):
        with torch.inference_mode():
            return model(torch.from_numpy(images)).numpy()

    variants = [("PyTorch", MODELS_DIR / "resnet18_best.pt", run_torch)]
    for name, file in [("ONNX Runtime FP32", "grocerylens_fp32.onnx"), ("ONNX Runtime INT8", "grocerylens_int8.onnx"),
                       ("ONNX Runtime INT8 dynamiczna", "grocerylens_int8_dynamic.onnx")]:
        if file == "grocerylens_int8_dynamic.onnx" and not (MODELS_DIR / file).exists():
            print(f"Pomijam {name}: brak {file}, utwórz go przez python -m src.quantize")
            continue
        session = open_session(MODELS_DIR / file, threads)
        variants.append((name, MODELS_DIR / file, lambda images, s=session: s.run(None, {"image": images})[0]))
    return variants


def measure(run, images: np.ndarray) -> tuple[float, float]:
    for _ in range(WARMUP):
        run(images)
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        run(images)
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times)), float(np.percentile(times, 95))


def machine(threads: int) -> dict:
    if platform.system() == "Darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    elif platform.system() == "Linux":
        lines = open("/proc/cpuinfo", encoding="utf-8").read().splitlines()
        cpu = next((line.split(":")[1].strip() for line in lines if line.startswith("model name")), "nieznany")
    else:
        cpu = platform.processor()
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") if hasattr(os, "sysconf") else 0
    return {"cpu": cpu, "cores": os.cpu_count(), "ram_gb": round(ram / 1024**3), "system": platform.platform(),
            "threads": threads, "torch": torch.__version__, "onnxruntime": onnxruntime.__version__}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    rows = []
    for batch in (1, 8):
        images = inputs(batch)
        for name, path, run in runners(args.threads):
            median, p95 = measure(run, images)
            rows.append({"model": name, "batch": batch, "median_ms": round(median, 2), "p95_ms": round(p95, 2),
                         "ms_per_image": round(median / batch, 2), "size_mb": round(path.stat().st_size / 1e6, 1)})
            print(rows[-1])
    save_table("benchmark", rows)
    info = machine(args.threads)
    (RESULTS_DIR / "machine.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(info)


if __name__ == "__main__":
    main()

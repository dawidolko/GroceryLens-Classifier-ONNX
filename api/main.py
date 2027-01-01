"""
API GroceryLens.

Przy starcie wczytuje jeden model ONNX i udostępnia trzy endpointy i stronę:
  GET  /health      - usługa działa i model jest wczytany
  GET  /model-info  - wariant modelu, wersja, klasy i metryki z testu
  POST /predict     - top-k klas dla wysłanego zdjęcia albo "unknown"
  GET  /            - strona z api/index.html: wybór zdjęcia i odpowiedź modelu;
                      przykładowe zdjęcia są pod adresem /samples

Ustawienia ze zmiennych środowiskowych:
  MODEL_VARIANT  fp32 albo int8 (domyślnie int8)
  MODEL_DIR      katalog z plikami .onnx i model_info.json (domyślnie models)
  MAX_UPLOAD_MB  największy przyjmowany plik w MB (domyślnie 10)
  TOP_K          liczba zwracanych klas (domyślnie 3)
  ORT_THREADS    liczba wątków ONNX Runtime (domyślnie 2)

load_model otwiera sesję ONNX Runtime i czyta model_info.json; gdy brakuje
pliku, aplikacja kończy start z czytelnym komunikatem. /predict odrzuca zły
typ pliku (415), za duży plik (413) oraz uszkodzone, za duże, za małe albo
za wąskie zdjęcia (400), zanim zdjęcie trafi do modelu. Telefon często zapisuje
zdjęcie obrócone i dopisuje w EXIF, jak je pokazać; exif_transpose obraca je do
pionu, tak jak robi to galeria w telefonie. Jeśli najwyższe prawdopodobieństwo
jest niższe niż unknown_threshold, etykietą jest "unknown".
"""

import io
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from api.preprocess import preprocess

MODEL_VARIANT = os.getenv("MODEL_VARIANT", "int8")
MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
PAGE = Path(__file__).with_name("index.html")
SAMPLES_DIR = Path(__file__).parents[1] / "samples"
MAX_UPLOAD_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024)
TOP_K = int(os.getenv("TOP_K", "3"))
ORT_THREADS = int(os.getenv("ORT_THREADS", "2"))
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_PIXELS = 40_000_000
MIN_SIDE = 32
MAX_ASPECT_RATIO = 10

Image.MAX_IMAGE_PIXELS = MAX_PIXELS

state = {}


def load_model():
    if MODEL_VARIANT not in ("fp32", "int8"):
        raise RuntimeError(f"MODEL_VARIANT musi mieć wartość fp32 albo int8, a ma {MODEL_VARIANT!r}")
    model_path = MODEL_DIR / f"grocerylens_{MODEL_VARIANT}.onnx"
    info_path = MODEL_DIR / "model_info.json"
    for path in (model_path, info_path):
        if not path.exists():
            raise RuntimeError(f"Brak pliku {path}. Najpierw wytrenuj i wyeksportuj model (zob. models/README.md).")

    options = ort.SessionOptions()
    options.intra_op_num_threads = ORT_THREADS
    session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
    info = json.loads(info_path.read_text(encoding="utf-8"))
    return session, info


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["session"], state["info"] = load_model()
    yield
    state.clear()


app = FastAPI(title="GroceryLens API", version="1.3.0", lifespan=lifespan)
app.mount("/samples", StaticFiles(directory=SAMPLES_DIR))


def softmax(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - logits.max())
    return exp / exp.sum()


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(PAGE)


@app.get("/health")
def health():
    return {"status": "ok", "model_variant": MODEL_VARIANT}


@app.get("/model-info")
def model_info():
    info = state["info"]
    return {
        "name": info["name"],
        "version": info["version"],
        "backbone": info["backbone"],
        "variant": MODEL_VARIANT,
        "num_classes": len(info["classes"]),
        "classes": info["classes"],
        "unknown_threshold": info["unknown_threshold"],
        "test_metrics": info.get("metrics", {}).get(MODEL_VARIANT, {}),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(415, f"Nieobsługiwany typ pliku {file.content_type}. Wyślij zdjęcie JPEG, PNG albo WebP.")

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Plik jest większy niż {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")

    try:
        image = Image.open(io.BytesIO(data))
        width, height = image.size
        if width * height > MAX_PIXELS:
            raise HTTPException(400, "Zdjęcie ma za dużo pikseli.")
        if min(width, height) < MIN_SIDE or max(width, height) / min(width, height) > MAX_ASPECT_RATIO:
            raise HTTPException(400, "Zdjęcie jest za małe albo za wąskie.")
        image = ImageOps.exif_transpose(image)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError):
        raise HTTPException(400, "Plik nie jest poprawnym zdjęciem.")

    session = state["session"]
    batch = preprocess(image)
    logits = session.run(None, {session.get_inputs()[0].name: batch})[0][0]
    probabilities = softmax(logits)

    classes = state["info"]["classes"]
    threshold = state["info"]["unknown_threshold"]
    best = np.argsort(probabilities)[::-1][:TOP_K]
    top_k = [{"class": classes[i], "probability": round(float(probabilities[i]), 4)} for i in best]
    label = top_k[0]["class"] if top_k[0]["probability"] >= threshold else "unknown"
    return {"label": label, "unknown_threshold": threshold, "top_k": top_k}

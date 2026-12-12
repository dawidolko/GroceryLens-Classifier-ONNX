"""
GroceryLens API.

Loads one ONNX model at startup and serves three endpoints:
  GET  /health      - the service is up and the model is loaded
  GET  /model-info  - model variant, version, classes and test metrics
  POST /predict     - top-k classes for an uploaded photo, or "unknown"

Settings come from environment variables:
  MODEL_VARIANT  fp32 or int8 (default int8)
  MODEL_DIR      folder with the .onnx files and model_info.json (default models)
  MAX_UPLOAD_MB  largest accepted file in MB (default 10)
  TOP_K          number of classes returned (default 3)
  ORT_THREADS    ONNX Runtime threads (default 2)
"""

import io
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from api.preprocess import preprocess

MODEL_VARIANT = os.getenv("MODEL_VARIANT", "int8")
MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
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
    """
    Opens the ONNX Runtime session and reads model_info.json.
    Fails at startup with a clear message when a file is missing.
    """
    if MODEL_VARIANT not in ("fp32", "int8"):
        raise RuntimeError(f"MODEL_VARIANT must be fp32 or int8, got {MODEL_VARIANT!r}")
    model_path = MODEL_DIR / f"grocerylens_{MODEL_VARIANT}.onnx"
    info_path = MODEL_DIR / "model_info.json"
    for path in (model_path, info_path):
        if not path.exists():
            raise RuntimeError(f"Missing {path}. Train and export the model first (see models/README.md).")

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


app = FastAPI(title="GroceryLens API", version="1.0.0", lifespan=lifespan)


def softmax(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - logits.max())
    return exp / exp.sum()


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
        raise HTTPException(415, f"Unsupported file type {file.content_type}. Send a JPEG, PNG or WebP image.")

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")

    try:
        image = Image.open(io.BytesIO(data))
        width, height = image.size
        if width * height > MAX_PIXELS:
            raise HTTPException(400, "The image has too many pixels.")
        if min(width, height) < MIN_SIDE or max(width, height) / min(width, height) > MAX_ASPECT_RATIO:
            raise HTTPException(400, "The image is too small or too narrow.")
        image.load()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError):
        raise HTTPException(400, "The file is not a valid image.")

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

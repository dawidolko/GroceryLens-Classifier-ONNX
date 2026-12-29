"""
Testy API na przykładowych plikach z katalogu samples, dla obu wariantów modelu.

samples/expected.json mówi, jaką etykietę powinno dostać każde zdjęcie: trzy produkty
ze zbioru testowego i jedno zdjęcie spoza 81 klas, które ma dostać "unknown".
Osobno sprawdzamy odpowiedzi 4xx na zły typ, uszkodzony i za duży plik.
"""

import json

import pytest
from fastapi.testclient import TestClient

import api.main as main
from src.config import MODELS_DIR, NUM_CLASSES, ROOT

SAMPLES = ROOT / "samples"
EXPECTED = json.loads((SAMPLES / "expected.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module", params=["fp32", "int8"])
def client(request):
    main.MODEL_VARIANT, main.MODEL_DIR = request.param, MODELS_DIR
    with TestClient(main.app) as test_client:
        yield test_client


def send(client, data: bytes, kind: str = "image/jpeg"):
    return client.post("/predict", files={"file": ("zdjecie.jpg", data, kind)})


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_variant": main.MODEL_VARIANT}


def test_model_info(client):
    info = client.get("/model-info").json()
    assert info["variant"] == main.MODEL_VARIANT
    assert info["num_classes"] == len(info["classes"]) == NUM_CLASSES
    assert set(info["test_metrics"]) == {"accuracy", "macro_f1"}


@pytest.mark.parametrize("name, label", EXPECTED.items())
def test_predict_on_samples(client, name, label):
    response = send(client, (SAMPLES / name).read_bytes())
    body = response.json()
    assert response.status_code == 200
    assert body["label"] == label
    probabilities = [entry["probability"] for entry in body["top_k"]]
    assert len(probabilities) == main.TOP_K
    assert probabilities == sorted(probabilities, reverse=True)


def test_wrong_type_is_rejected(client):
    assert send(client, b"tekst", "text/plain").status_code == 415


def test_broken_image_is_rejected(client):
    assert send(client, b"to nie jest zdjecie").status_code == 400


def test_too_big_file_is_rejected(client):
    assert send(client, b"0" * (main.MAX_UPLOAD_BYTES + 1)).status_code == 413

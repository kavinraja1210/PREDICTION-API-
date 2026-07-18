"""Tests for the image prediction API.

Uses whatever model MODEL_PATH points at (real MobileNetV2 or the demo model).
Run:  MODEL_PATH=models/demo-random.onnx pytest -q
"""

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # context manager triggers lifespan/model load
        yield c


def make_image_bytes(fmt: str = "JPEG", size=(320, 240)) -> bytes:
    img = Image.new("RGB", size, color=(180, 40, 40))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_predict_jpeg(client):
    r = client.post(
        "/predict",
        files={"file": ("cat.jpg", make_image_bytes("JPEG"), "image/jpeg")},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["filename"] == "cat.jpg"
    assert len(body["predictions"]) == 5
    top = body["predictions"][0]
    assert set(top) == {"label", "class_id", "confidence"}
    assert 0.0 <= top["confidence"] <= 1.0
    # predictions sorted by confidence
    confs = [p["confidence"] for p in body["predictions"]]
    assert confs == sorted(confs, reverse=True)


def test_predict_png_top_k(client):
    r = client.post(
        "/predict?top_k=3",
        files={"file": ("x.png", make_image_bytes("PNG"), "image/png")},
    )
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 3


def test_rejects_non_image_content_type(client):
    r = client.post(
        "/predict",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert r.status_code == 415


def test_rejects_corrupt_image(client):
    r = client.post(
        "/predict",
        files={"file": ("bad.jpg", b"\x00\x01\x02not an image", "image/jpeg")},
    )
    assert r.status_code == 400


def test_rejects_empty_file(client):
    r = client.post(
        "/predict",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert r.status_code == 400


def test_top_k_validation(client):
    r = client.post(
        "/predict?top_k=0",
        files={"file": ("x.jpg", make_image_bytes(), "image/jpeg")},
    )
    assert r.status_code == 422

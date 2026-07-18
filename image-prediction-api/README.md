# Image Prediction API

A FastAPI service that classifies images using an ONNX model — MobileNetV2 trained on ImageNet (1000 classes) by default. Upload an image, get back the top predicted labels with confidence scores.

## Quick start

```bash
pip install -r requirements.txt

# Download the real MobileNetV2 weights (~14 MB, checksum verified)
python scripts/download_model.py

uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Interactive docs are at http://localhost:8000/docs once running.

## Usage

```bash
curl -F "file=@cat.jpg" "http://localhost:8000/predict?top_k=5"
```

Example response:

```json
{
  "filename": "cat.jpg",
  "predictions": [
    {"label": "tabby", "class_id": 281, "confidence": 0.71234},
    {"label": "tiger cat", "class_id": 282, "confidence": 0.18455},
    {"label": "Egyptian cat", "class_id": 285, "confidence": 0.06612}
  ],
  "inference_ms": 24.51
}
```

### Endpoints

- `POST /predict` — multipart upload field `file`; optional query param `top_k` (1–25, default 5). Returns 400 for corrupt/empty files, 413 for files over 10 MB, 415 for non-image content types.
- `GET /health` — liveness check, reports whether the model is loaded.

## Swapping the model

Any ONNX classifier with input shape `(1, 3, 224, 224)` and 1000-class logits output works out of the box. Point the service at different files with environment variables:

```bash
MODEL_PATH=models/my-model.onnx LABELS_PATH=labels/my-labels.json uvicorn app.main:app
```

For a model with a different input size or label set, adjust `preprocess.py` (input size / normalization) and supply a matching labels JSON (a flat array of class names).

## Tests

The tests run against whatever model `MODEL_PATH` points at. For fast, download-free testing, generate a tiny random-weight model with the same interface:

```bash
pip install -r requirements-dev.txt
python scripts/make_demo_model.py
MODEL_PATH=models/demo-random.onnx pytest -q
```

## Docker

```bash
docker build -t image-prediction-api .
docker run -p 8000:8000 image-prediction-api
```

The Dockerfile downloads the model weights at build time, so containers start instantly.

## Project layout

```
app/
  main.py         FastAPI app: endpoints, validation, error handling
  model.py        ONNX Runtime session wrapper + top-k logic
  preprocess.py   ImageNet preprocessing (resize, crop, normalize) + softmax
labels/           ImageNet class labels (1000 names)
scripts/
  download_model.py   Fetch MobileNetV2 with SHA-256 verification
  make_demo_model.py  Build a tiny stand-in model for offline testing
tests/            pytest suite (7 tests: happy path + error cases)
```

## Production notes

- The model loads once at startup (FastAPI lifespan), so requests only pay inference cost (~15–30 ms on CPU for MobileNetV2).
- ONNX Runtime sessions are thread-safe for `run()`, so the single shared session works fine with uvicorn workers; scale out with `--workers N` or replicas behind a load balancer.
- Add auth, rate limiting, and CORS as needed for your deployment (e.g., `fastapi.middleware.cors.CORSMiddleware`).

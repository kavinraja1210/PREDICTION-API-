"""Image prediction API.

Run with:
    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from .model import ImageClassifier

logger = logging.getLogger("image-api")
logging.basicConfig(level=logging.INFO)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/bmp",
    "image/gif",
    "image/tiff",
}

classifier: ImageClassifier | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup."""
    global classifier
    classifier = ImageClassifier()
    logger.info("Model loaded from %s", classifier.model_path)
    yield


app = FastAPI(
    title="Image Prediction API",
    description="Classify images with an ONNX model (MobileNetV2 / ImageNet by default).",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": classifier is not None}


@app.post("/predict")
async def predict(
    file: UploadFile = File(..., description="Image file (JPEG, PNG, WebP, ...)"),
    top_k: int = Query(5, ge=1, le=25, description="Number of predictions to return"),
):
    """Classify an uploaded image and return the top predictions."""
    if classifier is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet")

    if file.content_type and file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported content type: {file.content_type}",
        )

    image_bytes = await file.read()
    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File larger than 10 MB")

    start = time.perf_counter()
    try:
        predictions = classifier.predict(image_bytes, top_k=top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    elapsed_ms = (time.perf_counter() - start) * 1000
    return {
        "filename": file.filename,
        "predictions": predictions,
        "inference_ms": round(elapsed_ms, 2),
    }

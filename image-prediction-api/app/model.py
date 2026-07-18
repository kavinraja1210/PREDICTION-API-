"""ONNX Runtime wrapper around an image classification model."""

import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .preprocess import preprocess_image, softmax

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "mobilenetv2-7.onnx"
DEFAULT_LABELS_PATH = PROJECT_ROOT / "labels" / "imagenet-simple-labels.json"


class ImageClassifier:
    """Loads an ONNX classifier once and serves predictions."""

    def __init__(self, model_path: str | None = None, labels_path: str | None = None):
        model_path = model_path or os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH))
        labels_path = labels_path or os.environ.get("LABELS_PATH", str(DEFAULT_LABELS_PATH))

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at {model_path}. "
                "Run `python scripts/download_model.py` first, or set MODEL_PATH."
            )

        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.model_path = model_path

        with open(labels_path, encoding="utf-8") as f:
            self.labels: list[str] = json.load(f)

    def predict(self, image_bytes: bytes, top_k: int = 5) -> list[dict]:
        """Return the top_k predictions as [{label, class_id, confidence}, ...]."""
        tensor = preprocess_image(image_bytes)
        logits = self.session.run(None, {self.input_name: tensor})[0][0]
        probs = softmax(logits.astype(np.float32))

        top_k = max(1, min(top_k, len(self.labels)))
        top_idx = np.argsort(probs)[::-1][:top_k]
        return [
            {
                "label": self.labels[i] if i < len(self.labels) else f"class_{i}",
                "class_id": int(i),
                "confidence": round(float(probs[i]), 5),
            }
            for i in top_idx
        ]

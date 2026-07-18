"""Image preprocessing for ImageNet-style classifiers (MobileNetV2, ResNet, etc.)."""

import io

import numpy as np
from PIL import Image

# Standard ImageNet normalization
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_image(image_bytes: bytes, size: int = 224) -> np.ndarray:
    """Decode raw image bytes and return a (1, 3, size, size) float32 tensor.

    Pipeline: decode -> RGB -> resize shorter side to 256 -> center crop ->
    scale to [0, 1] -> normalize with ImageNet stats -> NCHW layout.

    Raises:
        ValueError: if the bytes cannot be decoded as an image.
    """
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img = img.convert("RGB")
    except Exception as exc:
        raise ValueError("Could not decode file as an image") from exc

    # Resize shorter side to 256 while keeping aspect ratio, then center crop
    resize_target = 256
    w, h = img.size
    if w < h:
        new_w, new_h = resize_target, int(h * resize_target / w)
    else:
        new_w, new_h = int(w * resize_target / h), resize_target
    img = img.resize((new_w, new_h), Image.BILINEAR)

    left = (new_w - size) // 2
    top = (new_h - size) // 2
    img = img.crop((left, top, left + size, top + size))

    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = arr.transpose(2, 0, 1)  # HWC -> CHW
    return np.expand_dims(arr, axis=0)  # add batch dim


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)

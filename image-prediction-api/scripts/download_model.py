"""Download the MobileNetV2 ONNX model into ./models/.

Usage:
    python scripts/download_model.py
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://github.com/onnx/models/raw/main/validated/vision/classification/"
    "mobilenet/model/mobilenetv2-7.onnx"
)
SHA256 = "c1c513582d56afceff8516c73804e484c81c6a830712ab6d682253f4a3cd042f"
DEST = Path(__file__).resolve().parent.parent / "models" / "mobilenetv2-7.onnx"


def main() -> int:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        print(f"Model already exists at {DEST}")
        return 0

    print(f"Downloading MobileNetV2 (~14 MB) to {DEST} ...")
    urllib.request.urlretrieve(MODEL_URL, DEST)  # noqa: S310

    digest = hashlib.sha256(DEST.read_bytes()).hexdigest()
    if digest != SHA256:
        DEST.unlink()
        print("Checksum mismatch — download corrupted or URL changed.", file=sys.stderr)
        return 1

    print("Done. Checksum verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

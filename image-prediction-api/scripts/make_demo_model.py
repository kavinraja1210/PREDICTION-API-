"""Generate a tiny random-weight ONNX classifier for offline testing.

The demo model has the same interface as MobileNetV2 (input: 1x3x224x224,
output: 1x1000 logits) but random weights — predictions are meaningless.
Useful for running the API and tests without downloading real weights.

Usage:
    python scripts/make_demo_model.py
"""

from pathlib import Path

import numpy as np
from onnx import TensorProto, helper, numpy_helper

DEST = Path(__file__).resolve().parent.parent / "models" / "demo-random.onnx"


def main() -> None:
    rng = np.random.default_rng(42)

    # Global-average-pool the image, then one dense layer to 1000 classes.
    w = numpy_helper.from_array(
        rng.standard_normal((3, 1000)).astype(np.float32) * 0.1, name="W"
    )
    b = numpy_helper.from_array(np.zeros(1000, dtype=np.float32), name="B")

    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])
    out = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1000])

    nodes = [
        helper.make_node("GlobalAveragePool", ["input"], ["pooled"]),
        helper.make_node("Flatten", ["pooled"], ["flat"], axis=1),
        helper.make_node("Gemm", ["flat", "W", "B"], ["output"]),
    ]

    graph = helper.make_graph(nodes, "demo_classifier", [inp], [out], [w, b])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8
    )

    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_bytes(model.SerializeToString())
    print(f"Demo model written to {DEST}")


if __name__ == "__main__":
    main()

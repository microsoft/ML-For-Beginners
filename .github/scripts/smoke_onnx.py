"""Smoke test for the 4-Classification/4-Applied ONNX model.

Loads the committed model.onnx with onnxruntime and runs one inference, the same
way the lesson's index.html does in the browser (one row of 380 float32 flags).
"""
from pathlib import Path

import numpy as np
import onnxruntime as ort

MODEL = Path("4-Classification/4-Applied/solution/model.onnx")


def main():
    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    model_input = session.get_inputs()[0]
    width = model_input.shape[1]
    assert width == 380, f"expected 380 ingredient features, got {width}"

    row = np.zeros((1, width), dtype=np.float32)
    row[0, :3] = 1.0
    labels, probabilities = session.run(None, {model_input.name: row})

    assert len(labels) == 1, "expected exactly one predicted cuisine"
    print(f"ONNX model loaded; predicted cuisine: {labels[0]}")
    print(f"Probability output type: {type(probabilities).__name__}")


if __name__ == "__main__":
    main()

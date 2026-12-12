# R37-T001: Binary Classification Evaluation — Runnable Concept Example

## Connection to "Build a Cuisine Recommender Web App"
In 4-Classification/4-Applied, a trained classifier predicts whether an ingredient list matches a target cuisine (1 = target cuisine match, 0 = non-match) and exports an ONNX model for web inference. Before deploying a classifier to a web app, predictions (y_pred) must be evaluated against ground-truth labels (y_true) using a confusion matrix (TP, FN, FP, TN), Precision, and Recall.

## Public Inputs & Outputs
- y_true (List[int]): Ground-truth binary labels (1 for positive class, 0 for negative class).
- y_pred (List[int]): Predicted binary labels (1 or 0) in the exact same index order as y_true.
- zero_division (float, default 0.0): Explicit fallback value returned when a metric denominator (TP + FP for precision, or TP + FN for recall) equals 0.
- Output (dict): {"TP": int, "FN": int, "FP": int, "TN": int, "precision": float, "recall": float, "zero_denominator_policy": str}.

## Explicit Zero-Denominator Policy
When a classifier makes no positive predictions (TP + FP == 0), precision (TP / (TP + FP)) has a zero denominator. Under this module policy, precision returns 0.0 instead of raising ZeroDivisionError or returning NaN. Similarly, if TP + FN == 0, recall returns 0.0.

## Scope & Limitations (Simulation / Mock Notice)
- Simulated fixed fixtures only: Uses deterministic, hard-coded binary label arrays (y_true, y_pred) to isolate metric computation logic.
- No model training or ONNX runtime: Does not train a scikit-learn classifier, load cuisine.csv, run an ONNX model, or make claims about real model accuracy, cloud services, or hardware performance.

## Invocation & Automated Checks
```bash
python3 4-Classification/4-Applied/applied-labs/r37-t001/example.py
python3 -m unittest discover -s 4-Classification/4-Applied/applied-labs/r37-t001 -p "test_*.py"
```

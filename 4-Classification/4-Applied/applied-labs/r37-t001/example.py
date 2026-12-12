"""
R37-T001: Binary Classification Evaluation — Runnable Concept Example
Extends 4-Classification/4-Applied (Build a Cuisine Recommender Web App).

Zero-denominator policy:
- When TP + FP == 0 (no positive predictions made), precision is defined as 0.0
  rather than raising ZeroDivisionError or returning NaN.
- When TP + FN == 0 (no actual positive labels in y_true), recall is defined as 0.0.
"""

from typing import Dict, List


def evaluate_binary_classification(
    y_true: List[int],
    y_pred: List[int],
    zero_division: float = 0.0,
) -> Dict[str, float]:
    """Compute confusion matrix counts, precision, and recall for binary labels (0 or 1)."""
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Length mismatch: y_true has {len(y_true)} items, y_pred has {len(y_pred)} items."
        )
    if len(y_true) == 0:
        raise ValueError("Input label lists must not be empty.")

    valid_labels = {0, 1}
    for idx, (t, p) in enumerate(zip(y_true, y_pred)):
        if t not in valid_labels or p not in valid_labels or isinstance(t, bool) or isinstance(p, bool):
            raise ValueError(
                f"Invalid binary label at index {idx}: y_true={t!r}, y_pred={p!r}. Expected 0 or 1."
            )

    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)

    precision_denom = tp + fp
    recall_denom = tp + fn

    precision = (tp / precision_denom) if precision_denom > 0 else float(zero_division)
    recall = (tp / recall_denom) if recall_denom > 0 else float(zero_division)

    return {
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,
        "precision": precision,
        "recall": recall,
        "zero_denominator_policy": f"return {float(zero_division)} when denominator is 0",
    }


def main() -> None:
    # Fixture 1: Balanced binary cuisine-match simulation (Normal case)
    y_true_balanced = [1, 1, 0, 0]
    y_pred_balanced = [1, 0, 1, 0]
    balanced_result = evaluate_binary_classification(y_true_balanced, y_pred_balanced)

    print("=== Normal Fixture (Balanced Binary Labels) ===")
    print(f"y_true: {y_true_balanced}")
    print(f"y_pred: {y_pred_balanced}")
    print(f"Result: {balanced_result}\n")

    # Fixture 2: No positive predictions (Boundary zero-denominator case)
    y_true_no_pos_pred = [1, 1, 0, 0]
    y_pred_no_pos_pred = [0, 0, 0, 0]
    boundary_result = evaluate_binary_classification(y_true_no_pos_pred, y_pred_no_pos_pred)

    print("=== Boundary Fixture (No Positive Predictions) ===")
    print(f"y_true: {y_true_no_pos_pred}")
    print(f"y_pred: {y_pred_no_pos_pred}")
    print(f"Result: {boundary_result}")


if __name__ == "__main__":
    main()

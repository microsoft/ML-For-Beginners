"""Binary classification confusion matrix, precision/recall, and scenario assessment.

Simulation / fixture notice: Uses Python 3 standard library only and small fixed
binary label fixtures inspired by 2-Regression/4-Logistic. Does not require
scikit-learn, pandas, external datasets, or network access.

Zero-denominator policy:
    Under the default ``zero_denominator_policy="zero"``, when ``TP + FP == 0``
    (no positive predictions), ``precision`` is defined as ``0.0``; similarly,
    when ``TP + FN == 0`` (no actual positives), ``recall`` is defined as ``0.0``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class ClassificationMetrics:
    """Confusion matrix counts and precision/recall under an explicit zero policy."""

    tp: int
    fn: int
    fp: int
    tn: int
    precision: float
    recall: float
    zero_denominator_policy: str


def _validate_binary_labels(labels: Sequence[int], name: str) -> tuple[int, ...]:
    if isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence):
        raise TypeError(f"{name} must be a sequence of binary labels (0 or 1)")
    if len(labels) == 0:
        raise ValueError(f"{name} must not be empty")
    cleaned: list[int] = []
    for idx, val in enumerate(labels):
        if isinstance(val, bool) or not isinstance(val, int) or val not in (0, 1):
            raise ValueError(f"Label at {name}[{idx}] must be integer 0 or 1, got {val!r}")
        cleaned.append(val)
    return tuple(cleaned)


def evaluate_binary_classification(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    zero_denominator_policy: str = "zero",
) -> ClassificationMetrics:
    """Compute confusion matrix (TP, FN, FP, TN), precision, and recall.

    Zero-denominator policy:
        - ``"zero"`` (default): returns ``0.0`` if ``TP + FP == 0`` (precision) or
          ``TP + FN == 0`` (recall).
        - ``"raise"``: raises ``ZeroDivisionError`` on a zero denominator.
    """
    if zero_denominator_policy not in ("zero", "raise"):
        raise ValueError(
            f"Unsupported zero_denominator_policy {zero_denominator_policy!r}; expected 'zero' or 'raise'"
        )
    truth = _validate_binary_labels(y_true, "y_true")
    pred = _validate_binary_labels(y_pred, "y_pred")
    if len(truth) != len(pred):
        raise ValueError(f"Length mismatch: len(y_true)={len(truth)} != len(y_pred)={len(pred)}")

    tp = fn = fp = tn = 0
    for actual, predicted in zip(truth, pred):
        if actual == 1 and predicted == 1:
            tp += 1
        elif actual == 1 and predicted == 0:
            fn += 1
        elif actual == 0 and predicted == 1:
            fp += 1
        else:
            tn += 1

    pos_pred = tp + fp
    if pos_pred == 0:
        if zero_denominator_policy == "raise":
            raise ZeroDivisionError("Precision is undefined when TP + FP == 0")
        precision = 0.0
    else:
        precision = tp / pos_pred

    pos_true = tp + fn
    if pos_true == 0:
        if zero_denominator_policy == "raise":
            raise ZeroDivisionError("Recall is undefined when TP + FN == 0")
        recall = 0.0
    else:
        recall = tp / pos_true

    return ClassificationMetrics(
        tp=tp,
        fn=fn,
        fp=fp,
        tn=tn,
        precision=precision,
        recall=recall,
        zero_denominator_policy=zero_denominator_policy,
    )


def check_q1_predict_output() -> ClassificationMetrics:
    """Q1 (Predict an output): verify y_true=[1,1,0,0], y_pred=[1,0,1,0] -> TP=FN=FP=TN=1, P=R=0.5."""
    res = evaluate_binary_classification([1, 1, 0, 0], [1, 0, 1, 0])
    assert (res.tp, res.fn, res.fp, res.tn) == (1, 1, 1, 1)
    assert res.precision == 0.5
    assert res.recall == 0.5
    return res


def check_q2_diagnose_failure() -> str:
    """Q2 (Diagnose a failure): explain why naive division fails on all-zero predictions and mismatched lengths."""
    try:
        evaluate_binary_classification([1, 1, 0, 0], [0, 0, 0, 0], zero_denominator_policy="raise")
    except ZeroDivisionError as exc:
        zero_div_msg = str(exc)
    else:  # pragma: no cover
        raise AssertionError("Expected ZeroDivisionError under strict policy")

    try:
        evaluate_binary_classification([1, 0], [1])
    except ValueError as exc:
        mismatch_msg = str(exc)
    else:  # pragma: no cover
        raise AssertionError("Expected ValueError on mismatched label lengths")

    return f"diagnosed: {zero_div_msg}; {mismatch_msg}"


def check_q3_boundary_policy() -> ClassificationMetrics:
    """Q3 (Choose a boundary policy): all-negative predictions return precision=0.0 safely under 'zero' policy."""
    res = evaluate_binary_classification([1, 1, 0, 0], [0, 0, 0, 0], zero_denominator_policy="zero")
    assert res.tp == 0 and res.fp == 0 and res.fn == 2 and res.tn == 2
    assert res.precision == 0.0
    assert res.recall == 0.0
    return res


if __name__ == "__main__":
    print("Q1_PREDICT:", check_q1_predict_output())
    print("Q2_DIAGNOSE:", check_q2_diagnose_failure())
    print("Q3_BOUNDARY:", check_q3_boundary_policy())

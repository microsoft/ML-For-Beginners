"""Binary classification threshold & scenario assessment (2-Regression/4-Logistic).

Simulation / fixture notice: Uses Python 3 standard library only and small local
probability/label fixtures inspired by logistic regression threshold assessment.
Does not require scikit-learn, pandas, external datasets, or network access.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class ScenarioAssessment:
    """Confusion counts, metrics, and threshold policy decision for a scenario."""

    scenario_name: str
    threshold: float
    tp: int
    fn: int
    fp: int
    tn: int
    precision: float
    recall: float
    f1: float
    false_positive_rate: float
    approved: bool


def assess_logistic_scenario(
    scenario_name: str,
    y_true: Sequence[int],
    y_prob: Sequence[float],
    threshold: float = 0.5,
    min_recall: float = 0.70,
    max_fpr: float = 0.25,
) -> ScenarioAssessment:
    """Threshold predicted probabilities and assess recall/FPR operating targets."""
    if not scenario_name:
        raise ValueError("scenario_name must be non-empty")
    if len(y_true) == 0 or len(y_true) != len(y_prob):
        raise ValueError("y_true and y_prob must be non-empty and equal length")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold}")

    tp = fn = fp = tn = 0
    for actual, prob in zip(y_true, y_prob):
        if actual not in (0, 1):
            raise ValueError(f"y_true values must be 0 or 1, got {actual}")
        p = float(prob)
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"y_prob values must be in [0.0, 1.0], got {p}")
        pred = 1 if p >= threshold else 0
        if actual == 1 and pred == 1:
            tp += 1
        elif actual == 1 and pred == 0:
            fn += 1
        elif actual == 0 and pred == 1:
            fp += 1
        else:
            tn += 1

    precision = round(tp / (tp + fp), 6) if (tp + fp) > 0 else 0.0
    recall = round(tp / (tp + fn), 6) if (tp + fn) > 0 else 0.0
    f1 = (
        round(2.0 * precision * recall / (precision + recall), 6)
        if (precision + recall) > 0
        else 0.0
    )
    fpr = round(fp / (fp + tn), 6) if (fp + tn) > 0 else 0.0
    approved = (recall >= min_recall) and (fpr <= max_fpr)

    return ScenarioAssessment(
        scenario_name=scenario_name,
        threshold=threshold,
        tp=tp,
        fn=fn,
        fp=fp,
        tn=tn,
        precision=precision,
        recall=recall,
        f1=f1,
        false_positive_rate=fpr,
        approved=approved,
    )


if __name__ == "__main__":
    y_true_fixture = [1, 1, 1, 0, 0, 0]
    y_prob_fixture = [0.92, 0.78, 0.45, 0.60, 0.20, 0.10]
    balanced = assess_logistic_scenario("balanced-0.5", y_true_fixture, y_prob_fixture, threshold=0.5)
    sensitive = assess_logistic_scenario("high-recall-0.4", y_true_fixture, y_prob_fixture, threshold=0.4)
    print("BALANCED:", balanced)
    print("SENSITIVE:", sensitive)

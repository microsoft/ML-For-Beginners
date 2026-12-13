# R37-T010: Classification Evaluation — Scenario Assessment

> **Simulation / Fixture Notice:** Uses Python 3 standard library (`dataclasses`) and small local probability/label fixtures only. Does **not** require scikit-learn, pandas, external datasets, or network access.

## Connection to `2-Regression/4-Logistic` ("Logistic Regression")
In `2-Regression/4-Logistic/README.md`, logistic regression outputs class probabilities that are converted into binary predictions using a decision threshold, evaluated via confusion matrix metrics (`precision`, `recall`, `F1`, and false-positive rate). This lab implements a deterministic scenario assessor (`assess_logistic_scenario`) showing how shifting the decision threshold trades off recall against false-positive rate against explicit operating targets.

## Scenarios Covered
- **Normal:** On `y_true=[1, 1, 1, 0, 0, 0]`, `y_prob=[0.92, 0.78, 0.45, 0.60, 0.20, 0.10]`, `threshold=0.5` yields `recall=0.666667` (`approved=False`), whereas lowering `threshold=0.4` recovers all positives (`recall=1.0`, `approved=True` under `max_fpr=0.40`).
- **Boundary:** Exact `prob == threshold` classifies as positive (`1`); all-negative predictions safely return `precision=0.0`, `f1=0.0`.
- **Validation:** Empty sequences, mismatched lengths, non-binary labels, and out-of-range probabilities raise `ValueError`.

## Where Simplifications Stop
- Logistic model fitting, pumpkin dataset preprocessing, and ROC curve plotting are intentionally omitted.

## Run & Verify
- Run example: `python3 2-Regression/4-Logistic/applied-labs/r37-t010/example.py`
- Run unit tests: `python3 -m unittest discover -s 2-Regression/4-Logistic/applied-labs/r37-t010 -p "test_*.py" -v`

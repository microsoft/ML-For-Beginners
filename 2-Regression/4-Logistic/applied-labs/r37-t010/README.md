# R37-T010: Classification Evaluation — Scenario Assessment

> **Simulation / Fixture Notice:** Uses Python 3 standard library (`dataclasses`, `typing`) and fixed binary label fixtures only. Does **not** require scikit-learn, pandas, external datasets, or network access.

## Connection to `2-Regression/4-Logistic` ("Logistic regression to predict categories")
In `2-Regression/4-Logistic/README.md`, binary logistic regression predictions are compared against ground-truth labels (`0` or `1`) using confusion-matrix counts (`TP`, `FN`, `FP`, `TN`), `precision = TP / (TP + FP)`, and `recall = TP / (TP + FN)`. This lab implements `evaluate_binary_classification` with an explicit zero-denominator policy and three executable scenario-assessment questions.

## Contract & Zero-Denominator Policy
- **Exact contract:** `y_true=[1, 1, 0, 0]`, `y_pred=[1, 0, 1, 0]` -> `TP=1, FN=1, FP=1, TN=1`, `precision=0.5`, `recall=0.5`.
- **Zero-denominator policy (`"zero"`, default):** When `TP + FP == 0` (no positive predictions) or `TP + FN == 0` (no actual positives), returns `0.0` rather than raising `ZeroDivisionError`. Passing `zero_denominator_policy="raise"` surfaces `ZeroDivisionError` explicitly for diagnostics.

## Scenario Assessment: Three Applied Questions
1. **Predict an output (`check_q1_predict_output`):**
   - *Question:* Given `y_true=[1, 1, 0, 0]` and `y_pred=[1, 0, 1, 0]`, what are `TP, FN, FP, TN`, `precision`, and `recall`?
   - *Answer & Rationale:* Index 0 is `TP` (`1,1`), index 1 is `FN` (`1,0`), index 2 is `FP` (`0,1`), and index 3 is `TN` (`0,0`). Thus `precision = 1 / (1 + 1) = 0.5` and `recall = 1 / (1 + 1) = 0.5`.
2. **Diagnose a failure (`check_q2_diagnose_failure`):**
   - *Question:* Why does an evaluator fail when `y_pred=[0, 0, 0, 0]` under strict division or when `len(y_true) != len(y_pred)`?
   - *Answer & Rationale:* All-zero predictions make `TP + FP == 0` (division by zero in `TP / (TP + FP)`), while unequal label lengths cannot pair predicted labels with ground truth and must fail fast with `ValueError`.
3. **Choose a boundary policy (`check_q3_boundary_policy`):**
   - *Question:* When a conservative model emits zero positive predictions (`[0, 0, 0, 0]`), should `precision` return `0.0` or crash evaluation?
   - *Answer & Rationale:* Returning `precision = 0.0` under `zero_denominator_policy="zero"` keeps batch monitoring pipelines safe while clearly flagging zero useful positive detections (`TP = 0, FP = 0`).

## Where Simplifications Stop
- Logistic regression fitting, probability calibration, pumpkin dataset encoding, and ROC curves are intentionally omitted.

## Run & Verify
- Run example: `python3 2-Regression/4-Logistic/applied-labs/r37-t010/example.py`
- Run unit tests: `python3 -m unittest discover -s 2-Regression/4-Logistic/applied-labs/r37-t010 -p "test_*.py" -v`

# Evidence: R37-T010 (`2-Regression/4-Logistic`)

- **Tool Versions:** `Python 3.14.7` (standard library only: `dataclasses`, `typing`, `unittest`)
- **Inputs & Expected vs. Actual Results:**
  1. `evaluate_binary_classification([1, 1, 0, 0], [1, 0, 1, 0])`:
     - Expected: `TP=1, FN=1, FP=1, TN=1`, `precision=0.5`, `recall=0.5`
     - Actual: `ClassificationMetrics(tp=1, fn=1, fp=1, tn=1, precision=0.5, recall=0.5, zero_denominator_policy='zero')`
  2. `evaluate_binary_classification([1, 1, 0, 0], [0, 0, 0, 0])`:
     - Expected: `precision=0.0` under `"zero"` policy
     - Actual: `ClassificationMetrics(tp=0, fn=2, fp=0, tn=2, precision=0.0, recall=0.0, zero_denominator_policy='zero')`
  3. Applied questions (`check_q1_predict_output`, `check_q2_diagnose_failure`, `check_q3_boundary_policy`):
     - All three executable checks passed.

## Automated Check Output (`exit code 0`)

Command:
```bash
python3 -m unittest discover -s 2-Regression/4-Logistic/applied-labs/r37-t010 -p "test_*.py" -v
```

Output:
```text
test_boundary_no_positive_predictions_returns_zero_precision (test_example.TestBinaryClassificationScenarioAssessment.test_boundary_no_positive_predictions_returns_zero_precision) ... ok
test_deliberate_wrong_result_check (test_example.TestBinaryClassificationScenarioAssessment.test_deliberate_wrong_result_check) ... ok
test_exact_contract_confusion_matrix_precision_and_recall (test_example.TestBinaryClassificationScenarioAssessment.test_exact_contract_confusion_matrix_precision_and_recall) ... ok
test_failure_invalid_labels_lengths_or_policy_raise_value_error (test_example.TestBinaryClassificationScenarioAssessment.test_failure_invalid_labels_lengths_or_policy_raise_value_error) ... ok
test_three_applied_questions_executable_checks (test_example.TestBinaryClassificationScenarioAssessment.test_three_applied_questions_executable_checks) ... ok

----------------------------------------------------------------------
Ran 5 tests in 0.000s

OK
```

## Deliberate-Failure Check (`exit code 1`)

Command:
```bash
DELIBERATE_FAIL_R37_T010=1 python3 -m unittest discover -s 2-Regression/4-Logistic/applied-labs/r37-t010 -p "test_*.py" -v
```

Output (`exit code 1`):
```text
test_boundary_no_positive_predictions_returns_zero_precision (test_example.TestBinaryClassificationScenarioAssessment.test_boundary_no_positive_predictions_returns_zero_precision) ... ok
test_deliberate_wrong_result_check (test_example.TestBinaryClassificationScenarioAssessment.test_deliberate_wrong_result_check) ... FAIL
test_exact_contract_confusion_matrix_precision_and_recall (test_example.TestBinaryClassificationScenarioAssessment.test_exact_contract_confusion_matrix_precision_and_recall) ... ok
test_failure_invalid_labels_lengths_or_policy_raise_value_error (test_example.TestBinaryClassificationScenarioAssessment.test_failure_invalid_labels_lengths_or_policy_raise_value_error) ... ok
test_three_applied_questions_executable_checks (test_example.TestBinaryClassificationScenarioAssessment.test_three_applied_questions_executable_checks) ... ok

======================================================================
FAIL: test_deliberate_wrong_result_check (test_example.TestBinaryClassificationScenarioAssessment.test_deliberate_wrong_result_check)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "2-Regression/4-Logistic/applied-labs/r37-t010/test_example.py", line 54, in test_deliberate_wrong_result_check
    self.assertEqual(m.precision, 0.99)
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^
AssertionError: 0.5 != 0.99

----------------------------------------------------------------------
Ran 5 tests in 0.001s

FAILED (failures=1)
```

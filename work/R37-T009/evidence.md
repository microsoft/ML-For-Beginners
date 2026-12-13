# Evidence: R37-T009 (`1-Introduction/2-history-of-ML`)

- **Tool Versions:** `Python 3.14.7` (standard library only: `dataclasses`, `typing`, `unittest`)
- **Inputs & Expected vs. Actual Results:**
  1. Complete fictional scenarios (`1956-symbolic-expert-kb`, `1970-perceptron-archive`, `1993-smartphone-data-lake`) with `asset`, `threat`, `control`, `residual-risk`:
     - Expected: `status='pass'`, `missing_fields=()`, `flagged_for_review=False`
     - Actual: `PASS: RubricCheckResult(scenario_id='1956-symbolic-expert-kb', status='pass', missing_fields=(), flagged_for_review=False, reason='Complete scenario passes structural rubric')`
  2. Scenario missing `asset`:
     - Expected: `status='fail'`, `'asset' in missing_fields`
     - Actual: `FAIL_NO_ASSET: RubricCheckResult(scenario_id='missing-asset', status='fail', missing_fields=('asset',), flagged_for_review=False, reason='Missing required rubric field(s): asset')`
  3. Scenario with control unrelated to threat:
     - Expected: `status='review'`, `flagged_for_review=True`
     - Actual: `REVIEW_UNRELATED: RubricCheckResult(scenario_id='unrelated-control', status='review', missing_fields=(), flagged_for_review=True, reason="Control 'paint the server rack blue' appears unrelated to threat 'unauthorized data exfiltration'")`
  4. Controlled 3-configuration comparison on 6 local cases:
     - `presence_only`: `exact_matches=4, accuracy=0.6667, false_passes=2, false_reviews=0`
     - `keyword_map`: `exact_matches=6, accuracy=1.0, false_passes=0, false_reviews=0`
     - `strict_exact_phrase`: `exact_matches=5, accuracy=0.8333, false_passes=0, false_reviews=1`

## Automated Check Output (`exit code 0`)

Command:
```bash
python3 -m unittest discover -s 1-Introduction/2-history-of-ML/applied-labs/r37-t009 -p "test_*.py" -v
```

Output:
```text
test_controlled_experiment_compares_three_configurations_and_tradeoffs (test_example.TestSecurityScenarioRubric.test_controlled_experiment_compares_three_configurations_and_tradeoffs) ... ok
test_deliberate_wrong_result_check (test_example.TestSecurityScenarioRubric.test_deliberate_wrong_result_check) ... ok
test_failure_unknown_mode_raises_value_error (test_example.TestSecurityScenarioRubric.test_failure_unknown_mode_raises_value_error) ... ok
test_scenario_without_asset_fails (test_example.TestSecurityScenarioRubric.test_scenario_without_asset_fails) ... ok
test_three_fictional_scenarios_have_required_fields_and_pass (test_example.TestSecurityScenarioRubric.test_three_fictional_scenarios_have_required_fields_and_pass) ... ok
test_unrelated_control_is_flagged_for_review (test_example.TestSecurityScenarioRubric.test_unrelated_control_is_flagged_for_review) ... ok

----------------------------------------------------------------------
Ran 6 tests in 0.000s

OK
```

## Deliberate-Failure Check (`exit code 1`)

Command:
```bash
DELIBERATE_FAIL_R37_T009=1 python3 -m unittest discover -s 1-Introduction/2-history-of-ML/applied-labs/r37-t009 -p "test_*.py" -v
```

Output (`exit code 1`):
```text
test_controlled_experiment_compares_three_configurations_and_tradeoffs (test_example.TestSecurityScenarioRubric.test_controlled_experiment_compares_three_configurations_and_tradeoffs) ... ok
test_deliberate_wrong_result_check (test_example.TestSecurityScenarioRubric.test_deliberate_wrong_result_check) ... FAIL
test_failure_unknown_mode_raises_value_error (test_example.TestSecurityScenarioRubric.test_failure_unknown_mode_raises_value_error) ... ok
test_scenario_without_asset_fails (test_example.TestSecurityScenarioRubric.test_scenario_without_asset_fails) ... ok
test_three_fictional_scenarios_have_required_fields_and_pass (test_example.TestSecurityScenarioRubric.test_three_fictional_scenarios_have_required_fields_and_pass) ... ok
test_unrelated_control_is_flagged_for_review (test_example.TestSecurityScenarioRubric.test_unrelated_control_is_flagged_for_review) ... ok

======================================================================
FAIL: test_deliberate_wrong_result_check (test_example.TestSecurityScenarioRubric.test_deliberate_wrong_result_check)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "1-Introduction/2-history-of-ML/applied-labs/r37-t009/test_example.py", line 70, in test_deliberate_wrong_result_check
    self.assertEqual(res.status, "fail")
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^
AssertionError: 'pass' != 'fail'
- pass
+ fail


----------------------------------------------------------------------
Ran 6 tests in 0.001s

FAILED (failures=1)
```

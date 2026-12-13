"""Unit tests for R37-T010 binary classification evaluation and scenario assessment."""

import os
import unittest

from example import (
    check_q1_predict_output,
    check_q2_diagnose_failure,
    check_q3_boundary_policy,
    evaluate_binary_classification,
)


class TestBinaryClassificationScenarioAssessment(unittest.TestCase):
    """Covers exact contract, zero-denominator policy, 3 applied checks, and validation."""

    def test_exact_contract_confusion_matrix_precision_and_recall(self) -> None:
        m = evaluate_binary_classification([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertEqual((m.tp, m.fn, m.fp, m.tn), (1, 1, 1, 1))
        self.assertEqual(m.precision, 0.5)
        self.assertEqual(m.recall, 0.5)

    def test_boundary_no_positive_predictions_returns_zero_precision(self) -> None:
        m = evaluate_binary_classification([1, 1, 0, 0], [0, 0, 0, 0])
        self.assertEqual((m.tp, m.fn, m.fp, m.tn), (0, 2, 0, 2))
        self.assertEqual(m.precision, 0.0)
        self.assertEqual(m.recall, 0.0)
        self.assertEqual(m.zero_denominator_policy, "zero")

    def test_three_applied_questions_executable_checks(self) -> None:
        q1 = check_q1_predict_output()
        self.assertEqual(q1.precision, 0.5)
        q2_msg = check_q2_diagnose_failure()
        self.assertIn("TP + FP == 0", q2_msg)
        self.assertIn("Length mismatch", q2_msg)
        q3 = check_q3_boundary_policy()
        self.assertEqual(q3.precision, 0.0)

    def test_failure_invalid_labels_lengths_or_policy_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_binary_classification([], [])
        with self.assertRaises(ValueError):
            evaluate_binary_classification([1, 0], [1])
        with self.assertRaises(ValueError):
            evaluate_binary_classification([1, 2], [1, 0])
        with self.assertRaises(ValueError):
            evaluate_binary_classification([True, False], [1, 0])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            evaluate_binary_classification([1, 0], [1, 0], zero_denominator_policy="invalid")

    def test_deliberate_wrong_result_check(self) -> None:
        m = evaluate_binary_classification([1, 1, 0, 0], [1, 0, 1, 0])
        if os.environ.get("DELIBERATE_FAIL_R37_T010") == "1":
            self.assertEqual(m.precision, 0.99)
        self.assertNotEqual(m.precision, 0.99)


if __name__ == "__main__":
    unittest.main()

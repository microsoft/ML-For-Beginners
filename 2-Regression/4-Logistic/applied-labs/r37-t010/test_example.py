"""Unit tests for R37-T010 logistic classification scenario assessment."""

import unittest
from example import assess_logistic_scenario


class TestLogisticScenarioAssessment(unittest.TestCase):
    """Covers threshold trade-offs, boundary ties, zero-denominator safety, and validation."""

    def test_normal_threshold_tradeoff_changes_approval(self) -> None:
        y_true = [1, 1, 1, 0, 0, 0]
        y_prob = [0.92, 0.78, 0.45, 0.60, 0.20, 0.10]

        at_05 = assess_logistic_scenario("balanced-0.5", y_true, y_prob, threshold=0.5)
        self.assertEqual((at_05.tp, at_05.fn, at_05.fp, at_05.tn), (2, 1, 1, 2))
        self.assertAlmostEqual(at_05.recall, round(2 / 3, 6))
        self.assertFalse(at_05.approved)

        at_04 = assess_logistic_scenario(
            "high-recall-0.4", y_true, y_prob, threshold=0.4, min_recall=0.90, max_fpr=0.40
        )
        self.assertEqual((at_04.tp, at_04.fn, at_04.fp, at_04.tn), (3, 0, 1, 2))
        self.assertEqual(at_04.recall, 1.0)
        self.assertTrue(at_04.approved)

    def test_boundary_exact_threshold_and_all_negative_predictions(self) -> None:
        res_exact = assess_logistic_scenario("exact-tie", [1, 0], [0.5, 0.49], threshold=0.5)
        self.assertEqual(res_exact.tp, 1)
        self.assertEqual(res_exact.tn, 1)

        res_none = assess_logistic_scenario("all-neg", [1, 0], [0.1, 0.2], threshold=0.9)
        self.assertEqual(res_none.precision, 0.0)
        self.assertEqual(res_none.f1, 0.0)
        self.assertFalse(res_none.approved)

    def test_failure_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            assess_logistic_scenario("empty", [], [])
        with self.assertRaises(ValueError):
            assess_logistic_scenario("mismatch", [1, 0], [0.5])
        with self.assertRaises(ValueError):
            assess_logistic_scenario("bad-prob", [1], [1.2])


if __name__ == "__main__":
    unittest.main()

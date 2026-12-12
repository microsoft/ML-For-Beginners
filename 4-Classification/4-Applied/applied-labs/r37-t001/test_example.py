import unittest
from example import evaluate_binary_classification


class TestBinaryClassificationEvaluation(unittest.TestCase):
    def test_normal_balanced_fixture(self):
        """Normal case: y_true=[1,1,0,0], y_pred=[1,0,1,0] -> TP=1, FN=1, FP=1, TN=1, precision=recall=0.5."""
        y_true = [1, 1, 0, 0]
        y_pred = [1, 0, 1, 0]
        res = evaluate_binary_classification(y_true, y_pred)

        self.assertEqual(res["TP"], 1)
        self.assertEqual(res["FN"], 1)
        self.assertEqual(res["FP"], 1)
        self.assertEqual(res["TN"], 1)
        self.assertAlmostEqual(res["precision"], 0.5)
        self.assertAlmostEqual(res["recall"], 0.5)

    def test_boundary_no_positive_predictions(self):
        """Boundary case: no positive predictions gives precision=0.0 under documented policy."""
        y_true = [1, 1, 0, 0]
        y_pred = [0, 0, 0, 0]
        res = evaluate_binary_classification(y_true, y_pred)

        self.assertEqual(res["TP"], 0)
        self.assertEqual(res["FN"], 2)
        self.assertEqual(res["FP"], 0)
        self.assertEqual(res["TN"], 2)
        self.assertEqual(res["precision"], 0.0)
        self.assertEqual(res["recall"], 0.0)

    def test_boundary_no_actual_positives(self):
        """Boundary case: no actual positives in y_true gives recall=0.0 under documented policy."""
        y_true = [0, 0, 0, 0]
        y_pred = [1, 0, 1, 0]
        res = evaluate_binary_classification(y_true, y_pred)

        self.assertEqual(res["TP"], 0)
        self.assertEqual(res["FN"], 0)
        self.assertEqual(res["FP"], 2)
        self.assertEqual(res["TN"], 2)
        self.assertEqual(res["precision"], 0.0)
        self.assertEqual(res["recall"], 0.0)

    def test_failure_length_mismatch(self):
        """Failure case: mismatched input lengths raise ValueError."""
        with self.assertRaises(ValueError):
            evaluate_binary_classification([1, 0, 1], [1, 0])

    def test_failure_empty_inputs(self):
        """Failure case: empty lists raise ValueError."""
        with self.assertRaises(ValueError):
            evaluate_binary_classification([], [])

    def test_failure_invalid_labels(self):
        """Failure case: labels outside {0, 1} raise ValueError."""
        with self.assertRaises(ValueError):
            evaluate_binary_classification([1, 2, 0], [1, 0, 0])
        with self.assertRaises(ValueError):
            evaluate_binary_classification([True, False], [1, 0])


if __name__ == "__main__":
    unittest.main()

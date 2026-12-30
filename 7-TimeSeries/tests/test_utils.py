import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
HELPERS = sorted(ROOT.rglob("utils.py"))


def load_helper(path):
    spec = importlib.util.spec_from_file_location("time_series_utils", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TimeSeriesCompatibilityTests(unittest.TestCase):
    def test_load_data_preserves_values_and_inserts_missing_hours(self):
        source = pd.DataFrame({
            "timestamp": ["2020-01-01 00:00:00", "2020-01-01 02:00:00"],
            "load": [10.0, 30.0],
        })
        with tempfile.TemporaryDirectory() as directory:
            source.to_csv(Path(directory) / "energy.csv", index=False)
            for path in HELPERS:
                with self.subTest(helper=str(path.relative_to(ROOT))):
                    result = load_helper(path).load_data(directory)
                    self.assertEqual(list(result.columns), ["load"])
                    pd.testing.assert_index_equal(
                        result.index, pd.date_range("2020-01-01", periods=3, freq="h")
                    )
                    np.testing.assert_equal(result["load"].to_numpy(), [10, np.nan, 30])

    def test_tensor_values_shapes_horizons_and_subset(self):
        dataset = pd.DataFrame({
            "load": np.arange(10, dtype=float),
            "temperature": np.arange(10, dtype=float) + 100,
            "site": np.full(10, 7.0),
        }, index=pd.date_range("2020-01-01", periods=10, freq="h"))
        structure = {
            "history": (range(-2, 1), ["load", "temperature"]),
            "context": (None, ["site"]),
        }
        for path in HELPERS:
            for horizon in (1, 3):
                with self.subTest(helper=str(path.relative_to(ROOT)), horizon=horizon):
                    tensors = load_helper(path).TimeSeriesTensor(
                        dataset, "load", horizon, structure
                    )
                    samples = 10 - 2 - horizon
                    self.assertEqual(tensors["target"].shape, (samples, horizon))
                    self.assertEqual(tensors["history"].shape, (samples, 3, 2))
                    self.assertEqual(tensors["context"].shape, (samples, 1))
                    expected_targets = np.array([
                        np.arange(t + 1, t + horizon + 1)
                        for t in range(2, 10 - horizon)
                    ])
                    np.testing.assert_array_equal(tensors["target"], expected_targets)
                    np.testing.assert_array_equal(
                        tensors["history"][0], [[0, 100], [1, 101], [2, 102]]
                    )
                    np.testing.assert_array_equal(tensors["context"], np.full((samples, 1), 7))
                    pd.testing.assert_index_equal(
                        tensors.dataframe.index, dataset.index[2:10 - horizon]
                    )
                    tensors.subset_data(tensors.dataframe.iloc[1:3])
                    np.testing.assert_array_equal(tensors["target"], expected_targets[1:3])

    def test_static_feature_can_feed_two_tensors(self):
        dataset = pd.DataFrame(
            {"load": [10, 20, 30], "site": [7, 7, 7], "capacity": [100, 100, 100]},
            index=pd.date_range("2020-01-01", periods=3, freq="h"),
        )
        structure = {
            "context": (None, ["site", "capacity"]),
            "location": (None, ["site"]),
        }
        for path in HELPERS:
            with self.subTest(helper=str(path.relative_to(ROOT))):
                inputs = load_helper(path).TimeSeriesTensor(dataset, "load", 1, structure)
                np.testing.assert_array_equal(inputs["target"], [[20], [30]])
                np.testing.assert_array_equal(inputs["context"], [[7, 100], [7, 100]])
                np.testing.assert_array_equal(inputs["location"], [[7], [7]])

    def test_input_column_named_like_a_horizon_keeps_its_values(self):
        dataset = pd.DataFrame(
            {"load": [10, 20, 30], "t+1": [12, 18, 25]},
            index=pd.date_range("2020-01-01", periods=3, freq="h"),
        )
        for path in HELPERS:
            with self.subTest(helper=str(path.relative_to(ROOT))):
                inputs = load_helper(path).TimeSeriesTensor(
                    dataset, "load", 1, {"forecast": (range(1), ["t+1"])}
                )
                np.testing.assert_array_equal(inputs["target"], [[20], [30]])
                np.testing.assert_array_equal(inputs["forecast"], [[[12]], [[18]]])

    def test_tensor_can_retain_incomplete_samples(self):
        dataset = pd.DataFrame(
            {"load": np.arange(6, dtype=float)},
            index=pd.date_range("2020-01-01", periods=6, freq="h"),
        )
        for path in HELPERS:
            with self.subTest(helper=str(path.relative_to(ROOT))):
                tensors = load_helper(path).TimeSeriesTensor(
                    dataset, "load", 2, {"history": (range(-1, 1), ["load"])},
                    drop_incomplete=False,
                )
                self.assertEqual(tensors["target"].shape, (6, 2))
                self.assertEqual(tensors["history"].shape, (6, 2, 1))
                self.assertTrue(np.isnan(tensors["history"][0, 0, 0]))
                self.assertTrue(np.isnan(tensors["target"][-1]).all())
                np.testing.assert_array_equal(tensors["target"][0], [1, 2])


if __name__ == "__main__":
    unittest.main()

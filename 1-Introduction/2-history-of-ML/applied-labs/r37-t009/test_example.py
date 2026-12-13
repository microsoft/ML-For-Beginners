"""Unit tests for R37-T009 security-scenario rubric checker and experiment."""

import os
import unittest

from example import (
    FICTIONAL_SCENARIOS,
    check_scenario_rubric,
    run_controlled_experiment,
)


class TestSecurityScenarioRubric(unittest.TestCase):
    """Covers complete pass, missing-asset fail, unrelated-control review, and experiment."""

    def test_three_fictional_scenarios_have_required_fields_and_pass(self) -> None:
        self.assertEqual(len(FICTIONAL_SCENARIOS), 3)
        for scenario in FICTIONAL_SCENARIOS:
            with self.subTest(scenario_id=scenario["id"]):
                res = check_scenario_rubric(scenario)
                self.assertEqual(res.status, "pass")
                self.assertEqual(res.missing_fields, ())
                self.assertFalse(res.flagged_for_review)

    def test_scenario_without_asset_fails(self) -> None:
        res = check_scenario_rubric(
            {
                "id": "no-asset",
                "asset": "",
                "threat": "tampering with rule logic",
                "control": "integrity checksum",
                "residual-risk": "unverified change",
            }
        )
        self.assertEqual(res.status, "fail")
        self.assertIn("asset", res.missing_fields)
        self.assertFalse(res.flagged_for_review)

    def test_unrelated_control_is_flagged_for_review(self) -> None:
        res = check_scenario_rubric(
            {
                "id": "unrelated-control",
                "asset": "Historical training dataset",
                "threat": "unauthorized data exfiltration",
                "control": "paint the server rack blue",
                "residual-risk": "exfiltration remains possible",
            }
        )
        self.assertEqual(res.status, "review")
        self.assertTrue(res.flagged_for_review)

    def test_controlled_experiment_compares_three_configurations_and_tradeoffs(self) -> None:
        summaries = {s.config_name: s for s in run_controlled_experiment()}
        self.assertEqual(len(summaries), 3)
        # presence_only lets unrelated controls pass (false_passes > 0)
        self.assertGreater(summaries["presence_only"].false_passes, 0)
        # keyword_map hits 6/6 on the bounded structural fixture
        self.assertEqual(summaries["keyword_map"].exact_matches, 6)
        self.assertEqual(summaries["keyword_map"].accuracy, 1.0)
        # strict_exact_phrase over-flags paraphrased valid controls (false_reviews > 0)
        self.assertGreater(summaries["strict_exact_phrase"].false_reviews, 0)

    def test_failure_unknown_mode_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            check_scenario_rubric(FICTIONAL_SCENARIOS[0], mode="nonexistent_mode")

    def test_deliberate_wrong_result_check(self) -> None:
        res = check_scenario_rubric(FICTIONAL_SCENARIOS[0])
        if os.environ.get("DELIBERATE_FAIL_R37_T009") == "1":
            self.assertEqual(res.status, "fail")
        self.assertNotEqual(res.status, "fail")


if __name__ == "__main__":
    unittest.main()

"""Unit tests for R37-T009 security-scenario rubric evaluation experiment."""

import unittest
from example import evaluate_security_scenario


class TestSecurityScenarioRubric(unittest.TestCase):
    """Covers passing, threshold-boundary, control-failure, and validation cases."""

    def test_normal_passing_scenario_meets_weights_and_controls(self) -> None:
        res = evaluate_security_scenario(
            "historical-archive-audit",
            {"data_provenance": 0.90, "access_boundary": 0.85, "audit_logging": 0.80},
            required_controls=["checksum_verified", "read_only_mount"],
            present_controls=["checksum_verified", "read_only_mount"],
        )
        self.assertTrue(res.passed)
        self.assertAlmostEqual(res.weighted_score, 0.8525)
        self.assertEqual(res.failed_dimensions, ())
        self.assertEqual(res.missing_controls, ())

    def test_failure_low_dimension_or_missing_control_blocks_pass(self) -> None:
        res = evaluate_security_scenario(
            "unverified-training-dump",
            {"data_provenance": 0.40, "access_boundary": 0.85, "audit_logging": 0.80},
            required_controls=["checksum_verified", "read_only_mount"],
            present_controls=["read_only_mount"],
        )
        self.assertFalse(res.passed)
        self.assertEqual(res.failed_dimensions, ("data_provenance",))
        self.assertEqual(res.missing_controls, ("checksum_verified",))

    def test_boundary_exact_threshold_passes(self) -> None:
        res = evaluate_security_scenario(
            "boundary-exact-0.75",
            {"data_provenance": 0.75, "access_boundary": 0.75, "audit_logging": 0.75},
            pass_threshold=0.75,
        )
        self.assertTrue(res.passed)
        self.assertEqual(res.weighted_score, 0.75)

    def test_failure_invalid_scores_or_missing_dimension_raise(self) -> None:
        with self.assertRaises(KeyError):
            evaluate_security_scenario("missing-dim", {"data_provenance": 0.9})
        with self.assertRaises(ValueError):
            evaluate_security_scenario(
                "out-of-range",
                {"data_provenance": 1.5, "access_boundary": 0.8, "audit_logging": 0.8},
            )


if __name__ == "__main__":
    unittest.main()

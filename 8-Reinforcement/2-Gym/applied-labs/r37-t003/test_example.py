"""Unit tests comparing step-by-step simulation with independent calculation."""

import unittest

from example import (
    EXPECTED_OUTCOME_TABLE,
    independent_net_displacement_eval,
    simulate_episode,
)


class TestFiniteStateRewardTrace(unittest.TestCase):
    """Covers normal, boundary, comparison, and failure scenarios."""

    def test_normal_two_rights_reaches_terminal_with_reward_one(self) -> None:
        summary = simulate_episode(["right", "right"])
        self.assertEqual(summary.final_state, 2)
        self.assertEqual(summary.total_reward, 1)
        self.assertEqual(summary.steps_taken, 2)
        self.assertTrue(summary.terminated)
        self.assertFalse(summary.capped)
        self.assertEqual([r.reward for r in summary.trace], [0, 1])

    def test_boundary_repeated_left_hits_five_step_cap_with_zero_reward(self) -> None:
        summary = simulate_episode(["left"] * 7)
        self.assertEqual(summary.final_state, 0)
        self.assertEqual(summary.total_reward, 0)
        self.assertEqual(summary.steps_taken, 5)
        self.assertFalse(summary.terminated)
        self.assertTrue(summary.capped)

    def test_boundary_terminal_stops_early_and_ignores_trailing_actions(self) -> None:
        summary = simulate_episode(["right", "right", "left", "right"])
        self.assertEqual(summary.final_state, 2)
        self.assertEqual(summary.total_reward, 1)
        self.assertEqual(summary.steps_taken, 2)

    def test_comparison_matches_independent_calculation_and_expected_table(self) -> None:
        for actions, expected in EXPECTED_OUTCOME_TABLE.items():
            sim = simulate_episode(actions)
            sim_tuple = (sim.final_state, sim.total_reward, sim.steps_taken, sim.terminated)
            ind_tuple = independent_net_displacement_eval(actions)
            self.assertEqual(sim_tuple, expected)
            self.assertEqual(ind_tuple, expected)
            self.assertEqual(sim_tuple, ind_tuple)

    def test_failure_invalid_action_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            simulate_episode(["right", "jump"])
        with self.assertRaises(ValueError):
            independent_net_displacement_eval(["right", "jump"])

    def test_failure_invalid_start_state_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            simulate_episode(["right"], start_state=5)


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np
import pandas as pd

from scripts.analyse_recovery_mechanisms import (
    action_diagnostics,
    boundary_diagnostics,
    conditional_mean,
    safe_ratio,
    validate_trajectory_grid,
)


class TestActionDiagnostics(unittest.TestCase):

    def make_frame(self, glucose, action):

        return pd.DataFrame({
            "decision": np.arange(len(glucose)),
            "pre_action_cgm": glucose,
            "applied_insulin_rate": action,
            "requested_basal": action,
        })

    def test_positive_relationship(self):

        frame = self.make_frame(
            [50, 100, 200],
            [0.01, 0.02, 0.04],
        )

        result = action_diagnostics(frame, 70, 180)

        self.assertAlmostEqual(
            result["cgm_action_correlation"],
            1.0,
        )

        self.assertAlmostEqual(
            result["cgm_action_slope"],
            0.0002,
        )

        self.assertAlmostEqual(
            result["action_change_per_100_mgdl"],
            0.02,
        )

        self.assertAlmostEqual(
            result["high_minus_low_action"],
            0.03,
        )

    def test_negative_relationship(self):

        frame = self.make_frame(
            [50, 100, 200],
            [0.04, 0.03, 0.01],
        )

        result = action_diagnostics(frame, 70, 180)

        self.assertAlmostEqual(
            result["cgm_action_correlation"],
            -1.0,
        )

        self.assertLess(
            result["high_minus_low_action"],
            0,
        )

    def test_constant_action(self):

        frame = self.make_frame(
            [50, 100, 200],
            [0.05, 0.05, 0.05],
        )

        result = action_diagnostics(frame, 70, 180)

        self.assertAlmostEqual(
            result["action_cv_pct"],
            0.0,
        )

        self.assertAlmostEqual(
            result["action_mean_abs_change"],
            0.0,
        )

    def test_missing_low_state(self):

        frame = self.make_frame(
            [100, 150, 200],
            [0.01, 0.02, 0.03],
        )

        result = action_diagnostics(frame, 70, 180)

        self.assertEqual(
            result["low_cgm_decisions"],
            0,
        )

        self.assertTrue(
            np.isnan(result["low_cgm_mean_action"])
        )

        self.assertTrue(
            np.isnan(result["high_minus_low_action"])
        )

    def test_zero_insulin(self):

        frame = self.make_frame(
            [50, 100, 200],
            [0.0, 0.0, 0.0],
        )

        result = action_diagnostics(frame, 70, 180)

        self.assertTrue(
            np.isnan(result["action_cv_pct"])
        )

    def test_invalid_values(self):

        frame = self.make_frame(
            [50, 100, 200],
            [0.01, np.nan, 0.03],
        )

        with self.assertRaises(RuntimeError):

            action_diagnostics(frame, 70, 180)

    def test_negative_action(self):

        frame = self.make_frame(
            [50, 100, 200],
            [0.01, -0.02, 0.03],
        )

        with self.assertRaises(RuntimeError):

            action_diagnostics(frame, 70, 180)


class TestBoundaries(unittest.TestCase):

    def test_known_boundaries(self):

        result = boundary_diagnostics(
            [0.0, 0.0005, 0.05, 0.0995, 0.1],
            (0.0, 0.1),
            0.01,
        )

        self.assertAlmostEqual(
            result["near_lower_pct"],
            40.0,
        )

        self.assertAlmostEqual(
            result["near_upper_pct"],
            40.0,
        )

        self.assertAlmostEqual(
            result["exact_upper_pct"],
            20.0,
        )

    def test_unavailable_bounds(self):

        result = boundary_diagnostics(
            [0.01, 0.02],
            None,
            0.01,
        )

        self.assertTrue(
            np.isnan(result["near_upper_pct"])
        )

    def test_out_of_bounds(self):

        with self.assertRaises(RuntimeError):

            boundary_diagnostics(
                [0.0, 0.2],
                (0.0, 0.1),
                0.01,
            )


class TestTrajectoryGrid(unittest.TestCase):

    def setUp(self):

        self.steps = pd.DataFrame({
            "patient_name": ["adult#004"] * 3,
            "episode_seed": [200000] * 3,
            "decision": [0, 1, 2],
        })

        self.episodes = pd.DataFrame({
            "patient_name": ["adult#004"],
            "episode_seed": [200000],
            "completed_steps": [3],
        })

    def test_valid_grid(self):

        validate_trajectory_grid(
            self.steps,
            self.episodes,
        )

    def test_duplicate_decision(self):

        steps = self.steps.copy()

        steps.loc[2, "decision"] = 1

        with self.assertRaises(RuntimeError):

            validate_trajectory_grid(
                steps,
                self.episodes,
            )

    def test_missing_decision(self):

        with self.assertRaises(RuntimeError):

            validate_trajectory_grid(
                self.steps.iloc[:2],
                self.episodes,
            )

    def test_nonconsecutive_decisions(self):

        steps = self.steps.copy()

        steps.loc[2, "decision"] = 4

        with self.assertRaises(AssertionError):

            validate_trajectory_grid(
                steps,
                self.episodes,
            )


class TestHelpers(unittest.TestCase):

    def test_safe_ratio(self):

        self.assertAlmostEqual(
            safe_ratio(2.0, 4.0),
            0.5,
        )

    def test_zero_denominator(self):

        self.assertTrue(
            np.isnan(safe_ratio(1.0, 0.0))
        )

    def test_conditional_mean(self):

        value, count = conditional_mean(
            np.array([1.0, 2.0, 3.0]),
            np.array([True, False, True]),
        )

        self.assertEqual(count, 2)

        self.assertAlmostEqual(value, 2.0)


if __name__ == "__main__":
    unittest.main()
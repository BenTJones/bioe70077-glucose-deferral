import unittest
import numpy as np
import pandas as pd
from scripts.analyse_failure_trajectories import (
    action_statistics,
    cgm_action_statistics,
    pretermination_statistics,
)


class TestActionStatistics(unittest.TestCase):

    def test_constant_action(self):
        result = action_statistics(
            [0.05, 0.05, 0.05]
        )

        self.assertAlmostEqual(
            result["action_mean"], 0.05
        )

        self.assertAlmostEqual(
            result["action_sd"], 0
        )

        self.assertAlmostEqual(
            result["action_cv_pct"], 0
        )

    def test_known_variability(self):
        result = action_statistics(
            [0.02, 0.04, 0.06]
        )

        expected_sd = np.sqrt(
            (0.02**2 + 0.02**2) / 3
        )

        self.assertAlmostEqual(
            result["action_sd"], expected_sd
        )

        self.assertAlmostEqual(
            result["action_cv_pct"],
            100 * expected_sd / 0.04,
        )

        self.assertAlmostEqual(
            result["action_range"], 0.04
        )

    def test_zero_mean(self):
        result = action_statistics([0, 0, 0])

        self.assertTrue(
            np.isnan(result["action_cv_pct"])
        )

    def test_negative_rate_rejected(self):
        with self.assertRaises(ValueError):
            action_statistics([0.05, -0.01])


class TestCGMActionStatistics(unittest.TestCase):

    def test_thresholds_and_paired_difference(self):
        result = cgm_action_statistics(
            cgm=[65, 70, 180, 181],
            rates=[0.01, 0.02, 0.03, 0.05],
            low=70,
            high=180,
        )

        self.assertEqual(
            result["low_decisions"], 1
        )

        self.assertEqual(
            result["in_range_decisions"], 2
        )

        self.assertEqual(
            result["high_decisions"], 1
        )

        self.assertAlmostEqual(
            result["high_minus_low_rate"],
            0.04,
        )

    def test_missing_high_state(self):
        result = cgm_action_statistics(
            cgm=[65, 100, 120],
            rates=[0.01, 0.02, 0.03],
            low=70,
            high=180,
        )

        self.assertEqual(
            result["high_decisions"], 0
        )

        self.assertTrue(
            np.isnan(
                result["high_minus_low_rate"]
            )
        )

    def test_mismatched_lengths(self):
        with self.assertRaises(ValueError):
            cgm_action_statistics(
                cgm=[65, 100],
                rates=[0.01],
                low=70,
                high=180,
            )


class TestPreterminationStatistics(unittest.TestCase):

    def test_adjacent_windows(self):
        trajectory = pd.DataFrame({
            "pre_action_cgm": [
                200, 100, 80, 60, 40
            ],
            "applied_insulin_rate": [
                0.1, 0.05, 0.05, 0.03, 0.03
            ],
            "disagreement": [
                0.9, 0.1, 0.1, 0.3, 0.3
            ],
        })

        result = pretermination_statistics(
            trajectory,
            window_steps=2,
        )

        self.assertAlmostEqual(
            result["pre_action_cgm_earlier"],
            90,
        )

        self.assertAlmostEqual(
            result["pre_action_cgm_final"],
            50,
        )

        self.assertAlmostEqual(
            result["pre_action_cgm_change"],
            -40,
        )

        self.assertAlmostEqual(
            result["applied_insulin_rate_change"],
            -0.02,
        )

        self.assertAlmostEqual(
            result["disagreement_change"],
            0.2,
        )

    def test_short_episode_excluded(self):
        trajectory = pd.DataFrame({
            "pre_action_cgm": [100, 80, 60],
            "applied_insulin_rate": [
                0.05, 0.05, 0.03
            ],
            "disagreement": [0.1, 0.2, 0.3],
        })

        self.assertIsNone(
            pretermination_statistics(
                trajectory,
                window_steps=2,
            )
        )

    def test_invalid_window(self):
        with self.assertRaises(ValueError):
            pretermination_statistics(
                pd.DataFrame(),
                window_steps=0,
            )


if __name__ == "__main__":
    unittest.main()
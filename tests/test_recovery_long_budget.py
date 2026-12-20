import unittest

import pandas as pd

from scripts.eval_recovery_long_budget import (
    horizon_bounds,
    paired_contrasts,
    competence_decision,
)


class TestHorizonBounds(unittest.TestCase):

    def test_full_completion(self):

        frame = pd.DataFrame({
            "completed_steps": [480],
            "tir_pct": [80.0],
            "tbr_70_pct": [10.0],
            "tbr_54_pct": [5.0],
        })

        result = horizon_bounds(frame)

        self.assertAlmostEqual(result["tir_pct_lower"].iloc[0], 80)
        self.assertAlmostEqual(result["tir_pct_upper"].iloc[0], 80)

    def test_partial_completion(self):

        frame = pd.DataFrame({
            "completed_steps": [240],
            "tir_pct": [80.0],
            "tbr_70_pct": [10.0],
            "tbr_54_pct": [5.0],
        })

        result = horizon_bounds(frame)

        self.assertAlmostEqual(result["tir_pct_lower"].iloc[0], 40)
        self.assertAlmostEqual(result["tir_pct_upper"].iloc[0], 90)

        self.assertAlmostEqual(result["tbr_70_pct_lower"].iloc[0], 5)
        self.assertAlmostEqual(result["tbr_70_pct_upper"].iloc[0], 55)

    def test_invalid_length(self):

        frame = pd.DataFrame({
            "completed_steps": [481],
        })

        with self.assertRaises(RuntimeError):
            horizon_bounds(frame)


class TestPairedContrasts(unittest.TestCase):

    def test_direction(self):

        frame = pd.DataFrame({
            "training_seed": [7201, 7201],
            "condition": ["short", "long"],
            "mean_tir_pct": [60.0, 75.0],
            "mean_tbr70_pct": [30.0, 10.0],
            "mean_tbr54_pct": [20.0, 5.0],
            "terminations": [0, 0],
            "mean_completion_pct": [100.0, 100.0],
        })

        result = paired_contrasts(frame)

        self.assertAlmostEqual(
            result["delta_mean_tir_pct"].iloc[0], 15
        )

        self.assertAlmostEqual(
            result["delta_mean_tbr70_pct"].iloc[0], -20
        )

    def test_missing_pair(self):

        frame = pd.DataFrame({
            "training_seed": [7201],
            "condition": ["short"],
        })

        with self.assertRaises(RuntimeError):
            paired_contrasts(frame)


class TestCompetenceDecision(unittest.TestCase):

    def make_frame(self):

        return pd.DataFrame({
            "training_seed": [7201, 7202, 7203],
            "condition": ["long"] * 3,
            "passed": [True] * 3,
            "passed_common": [True] * 3,
        })

    def test_all_pass(self):

        result = competence_decision(self.make_frame())

        self.assertTrue(result["advance"])
        self.assertEqual(result["passed_policies"], 3)

    def test_one_failure(self):

        frame = self.make_frame()

        frame.loc[1, "passed"] = False

        result = competence_decision(frame)

        self.assertFalse(result["advance"])
        self.assertEqual(result["passed_policies"], 2)

    def test_common_comparator_failure(self):

        frame = self.make_frame()

        frame.loc[2, "passed_common"] = False

        self.assertFalse(
            competence_decision(frame)["advance"]
        )

    def test_missing_seed(self):

        frame = self.make_frame().iloc[:2]

        with self.assertRaises(RuntimeError):
            competence_decision(frame)


if __name__ == "__main__":
    unittest.main()
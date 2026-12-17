import unittest

import pandas as pd

from scripts.analyse_recovery_gae import (
    action_statistics,
    advancement_rule,
)


class TestGAEAnalysis(unittest.TestCase):

    def test_advancement_pass(self):

        paired = pd.DataFrame({
            "delta_tbr70": [-3.0, -2.0, -1.0],
            "delta_tir": [2.0, 1.0, 3.0],
            "delta_terminations": [0, 0, 0],
        })

        self.assertTrue(
            all(advancement_rule(paired).values())
        )

    def test_one_failed_seed(self):

        paired = pd.DataFrame({
            "delta_tbr70": [-5.0, -4.0, 1.0],
            "delta_tir": [2.0, 1.0, 3.0],
            "delta_terminations": [0, 0, 0],
        })

        self.assertFalse(
            advancement_rule(paired)[
                "all_seeds_reduce_tbr70"
            ]
        )

    def test_additional_termination(self):

        paired = pd.DataFrame({
            "delta_tbr70": [-3.0, -2.0, -1.0],
            "delta_tir": [2.0, 1.0, 3.0],
            "delta_terminations": [0, 1, 0],
        })

        self.assertFalse(
            advancement_rule(paired)[
                "no_additional_terminations"
            ]
        )

    def test_linear_action_relationship(self):

        steps = pd.DataFrame({
            "controller": ["ppo"] * 3,
            "patient_name": ["synthetic"] * 3,
            "episode_seed": [1] * 3,
            "pre_action_cgm": [100.0, 150.0, 200.0],
            "applied_insulin_rate": [0.01, 0.02, 0.03],
        })

        result = action_statistics(steps).iloc[0]

        self.assertAlmostEqual(
            result["mean_action"], 0.02
        )

        self.assertAlmostEqual(
            result["cgm_action_correlation"], 1.0
        )

        self.assertAlmostEqual(
            result["cgm_action_slope"], 0.0002
        )


if __name__ == "__main__":
    unittest.main()
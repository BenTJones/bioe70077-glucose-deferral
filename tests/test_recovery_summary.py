import unittest

import numpy as np
import pandas as pd

from scripts.analyse_recovery_summary import (
    METRICS,
    competence,
    factorial_effects,
    summarise_conditions,
    verify_episode_pair,
    verify_reused_evaluation,
)


class TestCompetence(unittest.TestCase):

    def setUp(self):

        self.result = {
            "tir_pct": 75.0,
            "tbr_70_pct": 5.0,
            "worst_patient_tbr70_pct": 8.0,
            "terminations": 0,
            "completion_pct": 100.0,
        }

    def test_competent_policy(self):

        self.assertTrue(
            competence(self.result, 60.0, 62.0)
        )

    def test_patient_failure(self):

        self.result["worst_patient_tbr70_pct"] = 25.0

        self.assertFalse(
            competence(self.result, 60.0, 62.0)
        )

    def test_termination_failure(self):

        self.result["terminations"] = 1

        self.assertFalse(
            competence(self.result, 60.0, 62.0)
        )

    def test_random_comparator_failure(self):

        self.assertFalse(
            competence(self.result, 60.0, 76.0)
        )

    def test_partial_completion_failure(self):

        self.result["completion_pct"] = 99.0

        self.assertFalse(
            competence(self.result, 60.0, 62.0)
        )


class TestEpisodePairing(unittest.TestCase):

    def setUp(self):

        self.frame = pd.DataFrame({
            "patient_name": ["adult#004", "adult#005"],
            "episode_seed": [200000, 200000],
            "gymnasium_seed": [42, 42],
            "initial_bg": [110.0, 120.0],
            "patient_component_seed": [11, 12],
            "sensor_component_seed": [21, 22],
            "scenario_component_seed": [31, 32],
            "completed_steps": [480, 480],
            "terminated": [False, False],
            "truncated": [True, True],
        })

        for metric in METRICS:

            self.frame[metric] = 10.0

    def test_valid_pair(self):

        verify_episode_pair(
            self.frame,
            self.frame.iloc[::-1],
        )

    def test_seed_mismatch(self):

        changed = self.frame.copy()

        changed.loc[0, "scenario_component_seed"] = 999

        with self.assertRaises(RuntimeError):

            verify_episode_pair(
                self.frame,
                changed,
            )

    def test_patient_mismatch(self):

        changed = self.frame.copy()

        changed.loc[0, "patient_name"] = "adult#003"

        with self.assertRaises(RuntimeError):

            verify_episode_pair(
                self.frame,
                changed,
            )

    def test_reused_evaluation(self):

        verify_reused_evaluation(
            self.frame,
            self.frame.copy(),
        )

    def test_reused_metric_mismatch(self):

        changed = self.frame.copy()

        changed.loc[0, "tir_pct"] = 11.0

        with self.assertRaises(AssertionError):

            verify_reused_evaluation(
                self.frame,
                changed,
            )


class TestFactorialEffects(unittest.TestCase):

    def test_known_effects(self):

        rows = []

        for condition, value in [
            ("F0", 10.0),
            ("F1", 12.0),
            ("F2", 13.0),
            ("F3", 19.0),
        ]:

            row = {
                "experiment": "EXP-7F",
                "condition": condition,
                "training_seed": 7201,
                "scope": "validation",
            }

            for metric in METRICS:

                row[metric] = value

            rows.append(row)

        result = factorial_effects(
            pd.DataFrame(rows)
        )

        tir = result.loc[
            result["metric"] == "tir_pct"
        ].iloc[0]

        self.assertAlmostEqual(
            tir["curvature_main_effect"],
            4.0,
        )

        self.assertAlmostEqual(
            tir["ceiling_main_effect"],
            5.0,
        )

        self.assertAlmostEqual(
            tir["interaction"],
            4.0,
        )


class TestConditionSummary(unittest.TestCase):

    def make_policy(self, policy_id, value):

        row = {
            "experiment": "EXP-7D",
            "condition": "MLP",
            "scope": "validation",
            "policy_id": policy_id,
            "historical_control": False,
            "terminations": 0,
            "passed_mapping_specific": False,
            "passed_common": False,
        }

        for metric in METRICS:

            row[metric] = value

        return row

    def test_between_seed_statistics(self):

        frame = pd.DataFrame([
            self.make_policy("a", 60.0),
            self.make_policy("b", 70.0),
            self.make_policy("c", 80.0),
        ])

        result = summarise_conditions(frame).iloc[0]

        self.assertEqual(
            result["training_replicates"],
            3,
        )

        self.assertAlmostEqual(
            result["mean_tir_pct"],
            70.0,
        )

        self.assertAlmostEqual(
            result["sd_tir_pct"],
            10.0,
        )

    def test_single_seed_sd_undefined(self):

        frame = pd.DataFrame([
            self.make_policy("a", 60.0),
        ])

        result = summarise_conditions(frame).iloc[0]

        self.assertTrue(
            np.isnan(result["sd_tir_pct"])
        )


if __name__ == "__main__":
    unittest.main()
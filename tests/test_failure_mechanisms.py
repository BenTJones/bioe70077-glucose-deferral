import unittest
import numpy as np
import pandas as pd
from scripts.analyse_failure_mechanisms import (
    classify_termination,
    summarise,
    pair_cf,
    select_cases,
)


class TestTerminationClassification(unittest.TestCase):

    def test_lower_bound(self):
        self.assertEqual(
            classify_termination(True, 9.8),
            "lower_bound",
        )

    def test_upper_bound(self):
        self.assertEqual(
            classify_termination(True, 601.0),
            "upper_bound",
        )

    def test_strict_boundaries(self):
        for bg in (10.0, 600.0):
            self.assertEqual(
                classify_termination(False, bg),
                "not_terminated",
            )

    def test_completed_episode(self):
        self.assertEqual(
            classify_termination(False, 85.0),
            "not_terminated",
        )

    def test_unclassified_termination(self):
        self.assertEqual(
            classify_termination(True, 100.0),
            "unclassified",
        )

    def test_inconsistent_nontermination(self):
        with self.assertRaises(ValueError):
            classify_termination(False, 9.0)

    def test_nonfinite_bg(self):
        with self.assertRaises(ValueError):
            classify_termination(True, np.nan)


class TestFailureAggregation(unittest.TestCase):

    def test_failure_denominator(self):
        data = pd.DataFrame({
            "cohort": ["adult"] * 4,
            "controller": ["B"] * 4,
            "terminated": [True, True, False, False],
            "termination_cause": [
                "lower_bound",
                "upper_bound",
                "not_terminated",
                "not_terminated",
            ],
            "elapsed_minutes": [
                300, 600, 1440, 1440
            ],
            "completion_pct": [
                300 / 14.4, 600 / 14.4, 100, 100
            ],
            "mean_insulin_rate": [0.1] * 4,
            "total_insulin_u": [30, 60, 144, 144],
            "final_bg": [9, 601, 100, 100],
            "tbr_70_pct": [50, 0, 0, 0],
            "tbr_54_pct": [30, 0, 0, 0],
            "tir_pct": [50, 50, 100, 100],
        })

        result = summarise(
            data,
            ["cohort", "controller"],
        ).iloc[0]

        self.assertEqual(result["terminated_episodes"], 2)
        self.assertAlmostEqual(result["termination_pct"], 50)
        self.assertAlmostEqual(
            result["lower_bound_failure_pct"], 25
        )
        self.assertAlmostEqual(
            result["upper_bound_failure_pct"], 25
        )
        self.assertAlmostEqual(
            result["mean_termination_minutes"], 450
        )

    def test_no_terminations(self):
        data = pd.DataFrame({
            "cohort": ["adult"],
            "controller": ["D"],
            "terminated": [False],
            "termination_cause": ["not_terminated"],
            "elapsed_minutes": [1440],
            "completion_pct": [100],
            "mean_insulin_rate": [0.05],
            "total_insulin_u": [72],
            "final_bg": [100],
            "tbr_70_pct": [0],
            "tbr_54_pct": [0],
            "tir_pct": [100],
        })

        result = summarise(
            data, ["cohort", "controller"]
        ).iloc[0]

        self.assertEqual(result["termination_pct"], 0)
        self.assertTrue(
            np.isnan(result["mean_termination_minutes"])
        )


class TestCaseSelection(unittest.TestCase):

    def test_extremes_and_median(self):
        data = pd.DataFrame({
            "cohort": ["adult"] * 3,
            "ensemble_id": ["E01"] * 3,
            "patient_name": ["adult#003"] * 3,
            "episode_seed": [300000, 300001, 300002],
            "tbr_difference_pp": [-20, 5, 30],
        })

        cases = select_cases(data).set_index("case")

        self.assertEqual(
            cases.loc[
                "minimum_C_minus_F",
                "tbr_difference_pp",
            ],
            -20,
        )

        self.assertEqual(
            cases.loc[
                "median_C_minus_F",
                "tbr_difference_pp",
            ],
            5,
        )

        self.assertEqual(
            cases.loc[
                "maximum_C_minus_F",
                "tbr_difference_pp",
            ],
            30,
        )

    def test_median_tie_break(self):
        data = pd.DataFrame({
            "cohort": ["adult"] * 2,
            "ensemble_id": ["E02", "E01"],
            "patient_name": ["adult#003"] * 2,
            "episode_seed": [300000, 300000],
            "tbr_difference_pp": [10, 0],
        })

        cases = select_cases(data).set_index("case")

        self.assertEqual(
            cases.loc[
                "median_C_minus_F",
                "ensemble_id",
            ],
            "E01",
        )

    def test_missing_pair_rejected(self):
        data = pd.DataFrame({
            "cohort": ["adult"],
            "ensemble_id": ["E01"],
            "patient_name": ["adult#003"],
            "episode_seed": [300000],
            "controller": ["C"],
            "job_id": ["E01_C"],
            "tbr_70_pct": [10],
            "tir_pct": [90],
            "terminated": [False],
            "completion_pct": [100],
            "deferral_rate_pct": [10],
            "mean_insulin_rate": [0.05],
        })

        with self.assertRaises(ValueError):
            pair_cf(data)


if __name__ == "__main__":
    unittest.main()
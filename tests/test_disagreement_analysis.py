import unittest
import numpy as np
import pandas as pd
from scripts.analyse_disagreement import (
    average_precision,
    make_windows,
    summarise_windows,
)

class TestPredictionWindows(unittest.TestCase):

    def test_future_window_alignment(self):
        labels, _ = make_windows(
            bg=[100, 90, 80, 65, 60, 85],
            initial_bg=110,
            window_steps=3,
            threshold=70,
        )

        np.testing.assert_array_equal(
            labels,
            [False, True, True, True],
        )

    def test_current_row_is_first_future_outcome(self):
        labels, _ = make_windows(
            bg=[65, 100, 100, 100],
            initial_bg=100,
            window_steps=3,
            threshold=70,
        )

        np.testing.assert_array_equal(
            labels,
            [True, False],
        )

    def test_incident_eligibility(self):
        _, incident = make_windows(
            bg=[65, 60, 80, 90],
            initial_bg=100,
            window_steps=2,
            threshold=70,
        )

        np.testing.assert_array_equal(
            incident,
            [True, False, False, True],
        )

    def test_initial_low_glucose(self):
        _, incident = make_windows(
            bg=[80, 90, 100],
            initial_bg=60,
            window_steps=2,
            threshold=70,
        )

        np.testing.assert_array_equal(
            incident,
            [False, True, True],
        )

    def test_strict_event_threshold(self):
        labels, incident = make_windows(
            bg=[70, 70, 70],
            initial_bg=70,
            window_steps=2,
            threshold=70,
        )

        np.testing.assert_array_equal(
            labels,
            [False, False],
        )

        self.assertTrue(incident.all())

    def test_incomplete_episode(self):
        labels, incident = make_windows(
            bg=[100, 65],
            initial_bg=110,
            window_steps=3,
            threshold=70,
        )

        self.assertEqual(len(labels), 0)
        self.assertEqual(len(incident), 2)

    def test_episode_boundaries(self):
        first, _ = make_windows(
            bg=[100, 100],
            initial_bg=100,
            window_steps=3,
            threshold=70,
        )

        second, _ = make_windows(
            bg=[65, 60],
            initial_bg=100,
            window_steps=3,
            threshold=70,
        )

        self.assertEqual(len(first), 0)
        self.assertEqual(len(second), 0)

    def test_full_episode_window_count(self):
        labels, _ = make_windows(
            bg=np.full(480, 100.0),
            initial_bg=100,
            window_steps=10,
            threshold=70,
        )

        self.assertEqual(len(labels), 471)
        self.assertEqual(int(labels.sum()), 0)

    def test_invalid_bg(self):
        with self.assertRaises(ValueError):
            make_windows(
                bg=[100, np.nan, 80],
                initial_bg=100,
                window_steps=2,
                threshold=70,
            )


class TestAveragePrecision(unittest.TestCase):

    def test_perfect_ranking(self):
        value = average_precision(
            [1, 1, 0, 0],
            [0.9, 0.8, 0.2, 0.1],
        )

        self.assertAlmostEqual(value, 1.0)

    def test_known_example(self):
        value = average_precision(
            [1, 0, 1],
            [0.9, 0.8, 0.7],
        )

        self.assertAlmostEqual(
            value,
            5 / 6,
        )

    def test_reversed_ranking(self):
        value = average_precision(
            [0, 0, 1, 1],
            [0.9, 0.8, 0.2, 0.1],
        )

        self.assertAlmostEqual(
            value,
            (1 / 3 + 2 / 4) / 2,
        )

    def test_constant_score_equals_prevalence(self):
        value = average_precision(
            [1, 0, 0, 1],
            [0.5, 0.5, 0.5, 0.5],
        )

        self.assertAlmostEqual(value, 0.5)

    def test_tie_order_invariance(self):
        first = average_precision(
            [1, 0, 1, 0],
            [0.9, 0.9, 0.5, 0.1],
        )

        second = average_precision(
            [0, 1, 1, 0],
            [0.9, 0.9, 0.5, 0.1],
        )

        self.assertAlmostEqual(first, second)
        self.assertAlmostEqual(first, 7 / 12)

    def test_no_positive_events(self):
        value = average_precision(
            [0, 0, 0],
            [0.9, 0.5, 0.1],
        )

        self.assertTrue(np.isnan(value))

    def test_all_positive_events(self):
        value = average_precision(
            [1, 1, 1],
            [0.9, 0.5, 0.1],
        )

        self.assertAlmostEqual(value, 1.0)

    def test_empty_input(self):
        self.assertTrue(
            np.isnan(average_precision([], []))
        )

    def test_invalid_labels(self):
        with self.assertRaises(ValueError):
            average_precision(
                [0, 2, 1],
                [0.9, 0.5, 0.1],
            )

    def test_invalid_scores(self):
        with self.assertRaises(ValueError):
            average_precision(
                [0, 1],
                [0.9, np.nan],
            )


class TestWindowAccounting(unittest.TestCase):

    def test_all_state_and_incident_accounting(self):
        coverage = pd.DataFrame([{
            "ensemble_id": "E01",
            "cohort": "adult",
            "decisions": 5,
            "complete_windows": 3,
            "incomplete_windows": 2,
            "positive_windows": 2,
            "incident_states": 4,
            "incident_complete_windows": 2,
            "incident_incomplete_windows": 2,
            "incident_positive_windows": 1,
        }])

        windows = pd.DataFrame({
            "ensemble_id": ["E01"] * 3,
            "cohort": ["adult"] * 3,
            "event": [True, False, True],
            "incident_eligible": [True, True, False],
            "disagreement": [0.9, 0.3, 0.8],
            "observable_risk_score": [-100, -90, -80],
        })

        result = summarise_windows(
            coverage,
            windows,
        ).set_index("analysis")

        all_states = result.loc["all_states"]
        incident = result.loc["incident"]

        self.assertEqual(
            all_states["complete_windows"],
            3,
        )

        self.assertEqual(
            incident["complete_windows"],
            2,
        )

        self.assertAlmostEqual(
            all_states["event_prevalence"],
            2 / 3,
        )

        self.assertAlmostEqual(
            incident["event_prevalence"],
            0.5,
        )

        self.assertEqual(
            incident["excluded_incomplete_windows"],
            2,
        )


if __name__ == "__main__":
    unittest.main()
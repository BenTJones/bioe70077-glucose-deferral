import json
import unittest
import numpy as np
from src.eval.metrics import compute_episode_metrics

class TestEpisodeMetrics(unittest.TestCase):
    def setUp(self):
        self.data = {
            "bg": [50, 65, 100, 190, 270],
            "rewards": [1, -2, 3, -4, 5],
            "applied_insulin": [0, 1, 2, 3, 4],
            "sample_time": 3,
            "horizon_minutes": 15,
            "terminated": False,
            "truncated": True
        }

    def metrics(self, **overrides):
        data = dict(self.data)
        data.update(overrides)

        return compute_episode_metrics(**data)

    def test_glucose_range_metrics(self):
        result = self.metrics()
        self.assertEqual(result["tbr_70_pct"], 40.0)
        self.assertEqual(result["tbr_54_pct"], 20.0)
        self.assertEqual(result["tir_pct"], 20.0)
        self.assertEqual(result["tar_180_pct"], 40.0)
        self.assertEqual(result["tar_250_pct"], 20.0)

    def test_range_partition(self):
        result = self.metrics()
        total = (
            result["tbr_70_pct"]
            + result["tir_pct"]
            + result["tar_180_pct"]
        )
        self.assertAlmostEqual(total, 100.0)

    def test_threshold_boundaries(self):
        result = self.metrics(
            bg=[54, 70, 180, 250, 251]
        )

        self.assertEqual(result["tbr_70_pct"], 20.0)
        self.assertEqual(result["tbr_54_pct"], 0.0)
        self.assertEqual(result["tir_pct"], 40.0)
        self.assertEqual(result["tar_180_pct"], 40.0)
        self.assertEqual(result["tar_250_pct"], 20.0)

    def test_glucose_statistics(self):
        result = self.metrics(
            bg=[100, 100, 100, 200, 200]
        )

        expected_std = np.sqrt(2400)

        self.assertEqual(result["mean_bg"], 140.0)

        self.assertAlmostEqual(
            result["std_bg"],
            expected_std
        )

        self.assertAlmostEqual(
            result["cv_bg_pct"],
            100 * expected_std / 140
        )

        self.assertEqual(result["min_bg"], 100.0)
        self.assertEqual(result["max_bg"], 200.0)
        self.assertEqual(result["final_bg"], 200.0)

    def test_constant_glucose(self):
        result = self.metrics(
            bg=[120] * 5
        )

        self.assertEqual(result["std_bg"], 0.0)
        self.assertEqual(result["cv_bg_pct"], 0.0)
        self.assertEqual(result["tir_pct"], 100.0)

    def test_reward_accounting(self):
        result = self.metrics()

        self.assertEqual(
            result["cumulative_reward"],
            3.0
        )

        self.assertAlmostEqual(
            result["mean_step_reward"],
            0.6
        )

    def test_insulin_accounting(self):
        result = self.metrics()

        self.assertEqual(
            result["total_insulin_u"],
            30.0
        )

        self.assertEqual(
            result["mean_insulin_rate"],
            2.0
        )

        self.assertEqual(
            result["max_insulin_rate"],
            4.0
        )

    def test_full_episode_completion(self):
        result = self.metrics()

        self.assertEqual(result["completed_steps"], 5)
        self.assertEqual(result["expected_steps"], 5)
        self.assertEqual(result["elapsed_minutes"], 15)
        self.assertEqual(result["missing_minutes"], 0)
        self.assertEqual(result["completion_pct"], 100)
        self.assertTrue(result["horizon_reached"])
        self.assertFalse(result["terminated"])
        self.assertTrue(result["truncated"])

    def test_complete_episode_bounds(self):
        result = self.metrics()

        for metric in [
            "tbr_70", "tbr_54",
            "tir", "tar_180", "tar_250"
        ]:
            with self.subTest(metric=metric):
                observed = result[f"{metric}_pct"]

                self.assertEqual(
                    result[f"{metric}_lower_pct"],
                    observed
                )

                self.assertEqual(
                    result[f"{metric}_upper_pct"],
                    observed
                )

    def test_early_termination(self):
        result = self.metrics(
            horizon_minutes=30,
            terminated=True,
            truncated=False
        )

        self.assertEqual(result["completed_steps"], 5)
        self.assertEqual(result["expected_steps"], 10)
        self.assertEqual(result["completion_pct"], 50)
        self.assertEqual(result["missing_minutes"], 15)
        self.assertFalse(result["horizon_reached"])
        self.assertTrue(result["terminated"])

        self.assertEqual(result["tbr_70_pct"], 40)
        self.assertEqual(result["tbr_70_lower_pct"], 20)
        self.assertEqual(result["tbr_70_upper_pct"], 70)

        self.assertEqual(result["tir_lower_pct"], 10)
        self.assertEqual(result["tir_upper_pct"], 60)

    def test_termination_at_horizon(self):
        result = self.metrics(
            terminated=True,
            truncated=False
        )

        self.assertTrue(result["terminated"])
        self.assertTrue(result["horizon_reached"])
        self.assertEqual(result["completion_pct"], 100)

    def test_deferral_accounting(self):
        result = self.metrics(
            deferred=[0, 1, 0, 1, 1]
        )

        self.assertEqual(result["deferral_count"], 3)
        self.assertEqual(result["deferral_rate_pct"], 60)
        self.assertEqual(result["deferral_minutes"], 9)

    def test_never_defer(self):
        result = self.metrics(
            deferred=[0] * 5,
            action_changed=[0] * 5
        )

        self.assertEqual(result["deferral_count"], 0)
        self.assertEqual(result["deferral_rate_pct"], 0)
        self.assertEqual(result["action_changed_count"], 0)

        self.assertIsNone(
            result["changed_given_deferral_pct"]
        )

    def test_always_defer(self):
        result = self.metrics(
            deferred=[1] * 5
        )

        self.assertEqual(result["deferral_count"], 5)
        self.assertEqual(result["deferral_rate_pct"], 100)
        self.assertEqual(result["deferral_minutes"], 15)

    def test_changed_action_accounting(self):
        result = self.metrics(
            deferred=[0, 1, 0, 1, 1],
            action_changed=[0, 1, 0, 0, 1]
        )

        self.assertEqual(result["action_changed_count"], 2)

        self.assertEqual(
            result["action_changed_rate_pct"],
            40
        )

        self.assertAlmostEqual(
            result["changed_given_deferral_pct"],
            100 * 2 / 3
        )

    def test_missing_optional_metrics(self):
        result = self.metrics()

        for key in [
            "deferral_count",
            "deferral_rate_pct",
            "deferral_minutes",
            "action_changed_count",
            "action_changed_rate_pct",
            "changed_given_deferral_pct"
        ]:
            self.assertIsNone(result[key])

    def test_invalid_trajectories(self):
        invalid = [
            {"bg": []},
            {"bg": [[100] * 5]},
            {"bg": [np.nan] * 5},
            {"bg": [np.inf] * 5},
            {"bg": [-1] * 5},
            {"bg": [0] * 5},
            {"rewards": [1, 2]},
            {"rewards": [np.nan] * 5},
            {"applied_insulin": [1, 2]},
            {"applied_insulin": [-1] * 5},
            {"applied_insulin": [np.inf] * 5}
        ]

        for overrides in invalid:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    self.metrics(**overrides)

    def test_invalid_durations(self):
        invalid = [
            {"sample_time": 0},
            {"sample_time": -3},
            {"sample_time": np.inf},
            {"horizon_minutes": 0},
            {"horizon_minutes": 14},
            {"horizon_minutes": 12}
        ]

        for overrides in invalid:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    self.metrics(**overrides)

    def test_invalid_end_flags(self):
        invalid = [
            {"terminated": False, "truncated": False},
            {"terminated": True, "truncated": True},
            {"terminated": "False"},
            {"truncated": 1},
            {"horizon_minutes": 30}
        ]

        for overrides in invalid:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    self.metrics(**overrides)

    def test_invalid_deferral_flags(self):
        invalid = [
            {"deferred": [0, 1]},
            {"deferred": [0, 1, 2, 0, 1]},
            {"deferred": [np.nan] * 5},
            {"action_changed": [1] * 5},
            {
                "deferred": [0] * 5,
                "action_changed": [1] * 5
            },
            {
                "deferred": [1] * 5,
                "action_changed": [1, 0]
            }
        ]

        for overrides in invalid:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    self.metrics(**overrides)

    def test_json_serialisation(self):
        result = self.metrics(
            deferred=[0, 1, 0, 1, 1]
        )

        encoded = json.dumps(
            result,
            allow_nan=False
        )

        decoded = json.loads(encoded)

        self.assertEqual(result, decoded)


if __name__ == "__main__":
    unittest.main()
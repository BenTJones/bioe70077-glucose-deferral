import json
import unittest
from pathlib import Path
import numpy as np
from src.envs.simglucose_env import GlucoseControlEnv
from src.eval.rollout import (
    PPOController,
    RandomController,
    ZeroController,
    NativeReferenceController,
    run_episode
)


root = Path(__file__).resolve().parents[1]


class MockPolicy:
    def __init__(self):
        self.observation = None
        self.deterministic = None

    def predict(self, observation, deterministic):
        self.observation = observation.copy()
        self.deterministic = deterministic

        return np.array(
            [-1.0],
            dtype=np.float32
        ), None


class TestRollout(unittest.TestCase):
    def setUp(self):
        config = json.loads(
            (
                root / "configs/glucose_env_dev.json"
            ).read_text(encoding="utf-8")
        )

        config["horizon_minutes"] = 30
        self.env = GlucoseControlEnv(config)
        self.options = {
            "patient_name": "adult#001",
            "episode_seed": 100000
        }

    def tearDown(self):
        self.env.close()

    def execute(self, controller):
        return run_episode(
            env=self.env,
            controller=controller,
            patient_name=self.options["patient_name"],
            episode_seed=self.options["episode_seed"],
            gymnasium_seed=42
        )

    def test_rollout_length(self):
        metrics, rows = self.execute(
            ZeroController()
        )

        self.assertEqual(len(rows), 10)
        self.assertEqual(metrics["completed_steps"], 10)
        self.assertEqual(metrics["completion_pct"], 100)
        self.assertTrue(metrics["truncated"])
        self.assertFalse(metrics["terminated"])

    def test_metric_trajectory_alignment(self):
        metrics, rows = self.execute(
            ZeroController()
        )

        bg = np.array([
            row["bg"] for row in rows
        ])

        self.assertAlmostEqual(
            metrics["mean_bg"],
            bg.mean()
        )

        self.assertAlmostEqual(
            metrics["tbr_70_pct"],
            100 * np.mean(bg < 70)
        )

        self.assertAlmostEqual(
            metrics["cumulative_reward"],
            sum(row["reward"] for row in rows)
        )

    def test_zero_action_accounting(self):
        metrics, rows = self.execute(
            ZeroController()
        )

        self.assertEqual(
            metrics["total_insulin_u"],
            0.0
        )

        self.assertTrue(
            all(
                row["applied_insulin_rate"] == 0
                for row in rows
            )
        )

    def test_reference_rollout(self):
        metrics, rows = self.execute(
            NativeReferenceController()
        )

        self.assertGreater(len(rows), 0)

        self.assertAlmostEqual(
            metrics["total_insulin_u"],
            sum(
                row["applied_insulin_rate"]
                * row["sample_time"]
                for row in rows
            )
        )

    def test_deterministic_replay(self):
        first_metrics, first_rows = self.execute(
            ZeroController()
        )

        second_metrics, second_rows = self.execute(
            ZeroController()
        )

        self.assertEqual(
            first_metrics,
            second_metrics
        )

        self.assertEqual(
            first_rows,
            second_rows
        )

    def test_random_controller_reset(self):
        controller = RandomController(seed=123)
        controller.reset()
        first = [
            controller.predict(None, self.env)
            for _ in range(10)
        ]

        controller.reset()

        second = [
            controller.predict(None, self.env)
            for _ in range(10)
        ]

        self.assertEqual(first, second)

    def test_ppo_observation_interface(self):
        observation, _ = self.env.reset(
            seed=42,
            options=self.options
        )

        model = MockPolicy()
        controller = PPOController(model)

        action = controller.predict(
            observation,
            self.env
        )

        np.testing.assert_array_equal(
            model.observation,
            observation
        )

        self.assertEqual(
            model.observation.shape,
            (61,)
        )

        self.assertTrue(model.deterministic)

        self.assertEqual(action.basal, 0.0)
        self.assertEqual(action.bolus, 0.0)

    def test_decision_index_alignment(self):
        _, rows = self.execute(
            ZeroController()
        )

        for index, row in enumerate(rows, start=1):
            self.assertEqual(
                row["decision"],
                index
            )

            self.assertEqual(
                row["elapsed_minutes"],
                index * self.env.sample_time
            )


if __name__ == "__main__":
    unittest.main()
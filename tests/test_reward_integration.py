import json
import unittest
from pathlib import Path
from unittest.mock import patch
from simglucose.simulation.env import risk_index
from src.envs.simglucose_env import GlucoseControlEnv
root = Path(__file__).resolve().parents[1]

class TestRewardIntegration(unittest.TestCase):

    def setUp(self):
        config_path = root / "configs/glucose_env_dev.json"

        with config_path.open() as f:
            config = json.load(f)

        config.update({
            "partition": "train",
            "horizon_minutes": 30,
            "reward": "negative_risk_terminal",
            "reward_gamma": 0.99,
            "reward_risk_scale": 100.0,
            "learned_action_min": 0.0,
            "learned_action_max": 0.1,
        })

        self.env = GlucoseControlEnv(config)

        self.env.reset(
            seed=42,
            options={
                "patient_name": "adult#001",
                "episode_seed": 100000,
            },
        )

    def tearDown(self):
        self.env.close()

    def test_ordinary_transition(self):
        action = self.env.action_mapping.from_rate(0.022)

        _, reward, terminated, truncated, info = (
            self.env.step(action)
        )

        _, _, risk = risk_index(
            [float(self.env.last_step.observation.CGM)],
            1,
        )

        expected = -min(float(risk) / 100.0, 1.0)

        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertAlmostEqual(reward, expected)

    def test_horizon_truncation(self):
        action = self.env.action_mapping.from_rate(0.022)

        for _ in range(10):
            _, reward, terminated, truncated, info = (
                self.env.step(action)
            )

            self.assertFalse(terminated)

        self.assertTrue(truncated)

        _, _, risk = risk_index(
            [float(self.env.last_step.observation.CGM)],
            1,
        )

        expected = -min(float(risk) / 100.0, 1.0)

        self.assertAlmostEqual(reward, expected)

    def test_termination_penalty(self):
        action = self.env.action_mapping.from_rate(0.022)

        original_step = self.env.sim.step

        def forced_terminal_step(native_action):
            result = original_step(native_action)
            return result._replace(done=True)

        with patch.object(
            self.env.sim,
            "step",
            side_effect=forced_terminal_step,
        ):
            _, reward, terminated, truncated, info = (
                self.env.step(action)
            )

        expected = -sum(0.99 ** k for k in range(10))

        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertAlmostEqual(reward, expected)


if __name__ == "__main__":
    unittest.main()

import json
import unittest
from pathlib import Path
import numpy as np
from simglucose.controller.base import Action
from src.envs.simglucose_env import GlucoseControlEnv


root = Path(__file__).resolve().parents[1]


class TestGlucoseControlEnv(unittest.TestCase):

    def setUp(self):
        path = root / "configs" / "glucose_env_dev.json"
        self.config = json.loads(
            path.read_text(encoding="utf-8")
        )
        self.env = GlucoseControlEnv(self.config)
        self.options = {
            "patient_name": "adult#001",
            "episode_seed": 100000
        }

    def tearDown(self):
        self.env.close()

    def test_reset_interface(self):
        obs, info = self.env.reset(
            seed=42,
            options=self.options
        )
        self.assertTrue(
            self.env.observation_space.contains(obs)
        )
        self.assertEqual(
            info["patient_name"], "adult#001"
        )
        self.assertEqual(info["elapsed_minutes"], 0)
        self.assertNotIn("patient_state", info)

    def test_step_interface(self):
        self.env.reset(
            seed=42,
            options=self.options
        )
        action = np.array([-1.0], dtype=np.float32)
        obs, reward, terminated, truncated, info = (
            self.env.step(action)
        )

        self.assertTrue(
            self.env.observation_space.contains(obs)
        )

        self.assertTrue(np.isfinite(reward))

        self.assertIsInstance(terminated, bool)
        self.assertIsInstance(truncated, bool)

        self.assertEqual(info["elapsed_minutes"], 3)

    def test_partition_enforcement(self):
        with self.assertRaises(ValueError):
            self.env.reset(
                seed=42,
                options={
                    "patient_name": "child#001",
                    "episode_seed": 100000
                }
            )

    def test_component_seed_reproducibility(self):
        a = self.env.derive_seeds(42)
        b = self.env.derive_seeds(42)
        c = self.env.derive_seeds(43)

        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

        self.assertEqual(len(set(a.values())), 3)

    def test_deterministic_reset(self):
        obs1, info1 = self.env.reset(
            seed=42,
            options=self.options
        )

        obs2, info2 = self.env.reset(
            seed=42,
            options=self.options
        )

        np.testing.assert_array_equal(obs1, obs2)

        self.assertEqual(info1["bg"], info2["bg"])

        self.assertEqual(
            info1["component_seeds"],
            info2["component_seeds"]
        )

    def test_deterministic_trajectory(self):
        def rollout():
            obs, _ = self.env.reset(
                seed=42,
                options=self.options
            )

            values = [float(obs[0])]

            for _ in range(20):
                obs, reward, terminated, truncated, info = (
                    self.env.step(
                        np.array([-1.0], dtype=np.float32)
                    )
                )

                values.extend([
                    float(obs[0]),
                    reward,
                    info["bg"],
                    info["meal"]
                ])

                if terminated or truncated:
                    break

            return values

        np.testing.assert_array_equal(
            rollout(),
            rollout()
        )

    def test_native_action_equivalence(self):
        self.env.reset(
            seed=42,
            options=self.options
        )

        action = np.array([-1.0], dtype=np.float32)

        standard = self.env.step(action)

        self.env.reset(
            seed=42,
            options=self.options
        )

        native = self.env.step_native(
            Action(basal=0.0, bolus=0.0)
        )

        np.testing.assert_array_equal(
            standard[0], native[0]
        )

        self.assertEqual(standard[1:4], native[1:4])

        for key in [
            "bg",
            "meal",
            "applied_insulin_rate"
        ]:
            self.assertEqual(
                standard[4][key],
                native[4][key]
            )

    def test_pump_accounting(self):
        self.env.reset(
            seed=42,
            options=self.options
        )

        _, _, _, _, info = self.env.step_native(
            Action(basal=0.01, bolus=0.02)
        )

        expected = (
            info["applied_basal"]
            + info["applied_bolus"]
        )

        self.assertAlmostEqual(
            expected,
            info["applied_insulin_rate"],
            places=10
        )

    def test_horizon_truncation(self):
        config = dict(self.config)
        config["horizon_minutes"] = 6

        env = GlucoseControlEnv(config)

        try:
            env.reset(
                seed=42,
                options=self.options
            )

            action = np.array([-1.0], dtype=np.float32)
            _, _, terminated, truncated, _ = (
                env.step(action)
            )

            self.assertFalse(terminated)
            self.assertFalse(truncated)

            _, _, terminated, truncated, info = (
                env.step(action)
            )
            self.assertFalse(terminated)
            self.assertTrue(truncated)
            self.assertEqual(info["elapsed_minutes"], 6)
            with self.assertRaises(RuntimeError):
                env.step(action)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()

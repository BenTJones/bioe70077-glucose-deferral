import json
import unittest
from pathlib import Path
import numpy as np
from src.envs.observation_history import ObservationHistory
from src.envs.simglucose_env import GlucoseControlEnv

ROOT = Path(__file__).resolve().parents[1]

class TestObservationV2(unittest.TestCase):
    def setUp(self):
        self.history = ObservationHistory(
            history_steps=40,
            insulin_scale=0.05,
            include_clock=True,
        )

    def test_default_compatibility(self):
        history = ObservationHistory(20)

        history.reset(120.0)

        obs = history.append(
            130.0,
            0.05,
        )

        self.assertEqual(obs.shape, (61,))

        self.assertAlmostEqual(
            float(obs[21]),
            np.log1p(0.05),
            places=6,
        )

    def test_observation_shape(self):
        obs = self.history.reset(120.0)

        self.assertEqual(obs.shape, (123,))
        self.assertEqual(obs.dtype, np.float32)

        self.assertTrue(
            self.history.observation_space.contains(obs)
        )

    def test_clock_midnight(self):
        obs = self.history.reset(
            120.0,
            clock_minutes=0.0,
        )

        np.testing.assert_allclose(
            obs[-2:],
            [0.0, 1.0],
            atol=1e-6,
        )

    def test_clock_six_am(self):
        obs = self.history.reset(
            120.0,
            clock_minutes=360.0,
        )

        np.testing.assert_allclose(
            obs[-2:],
            [1.0, 0.0],
            atol=1e-6,
        )

    def test_clock_noon(self):
        obs = self.history.reset(
            120.0,
            clock_minutes=720.0,
        )

        np.testing.assert_allclose(
            obs[-2:],
            [0.0, -1.0],
            atol=1e-6,
        )

    def test_clock_periodicity(self):
        first = self.history.reset(
            120.0,
            clock_minutes=0.0,
        )

        second = self.history.reset(
            120.0,
            clock_minutes=1440.0,
        )

        np.testing.assert_array_equal(
            first,
            second,
        )

    def test_insulin_scaling(self):
        self.history.reset(120.0)

        obs = self.history.append(
            125.0,
            0.05,
            clock_minutes=3.0,
        )

        self.assertAlmostEqual(
            float(obs[41]),
            np.log(2.0),
            places=6,
        )

        self.assertEqual(obs[81], 1.0)

    def test_zero_insulin_scaling(self):
        self.history.reset(120.0)

        obs = self.history.append(
            125.0,
            0.0,
            clock_minutes=3.0,
        )

        self.assertEqual(obs[41], 0.0)

    def test_large_native_action(self):
        self.history.reset(120.0)

        obs = self.history.append(
            125.0,
            6.0,
            clock_minutes=3.0,
        )

        self.assertTrue(
            self.history.observation_space.contains(obs)
        )

    def test_missing_clock_rejected(self):
        self.history.reset(120.0)

        with self.assertRaises(ValueError):
            self.history.append(125.0, 0.05)

    def test_invalid_scale(self):
        for scale in [0, -1, np.nan, np.inf]:
            with self.subTest(scale=scale):
                with self.assertRaises(ValueError):
                    ObservationHistory(
                        40,
                        insulin_scale=scale,
                    )

    def test_invalid_clock(self):
        for clock in [-1, np.nan, np.inf]:
            with self.subTest(clock=clock):
                with self.assertRaises(ValueError):
                    self.history.reset(
                        120.0,
                        clock_minutes=clock,
                    )

    def test_reset_clears_history(self):
        self.history.reset(120.0)

        self.history.append(
            125.0,
            0.05,
            clock_minutes=3.0,
        )

        obs = self.history.reset(150.0)

        np.testing.assert_array_equal(
            obs[41:121],
            np.zeros(80),
        )

        np.testing.assert_allclose(
            obs[-2:],
            [0.0, 1.0],
        )


class TestEnvironmentObservationV2(unittest.TestCase):
    def setUp(self):
        path = ROOT / "configs/glucose_env_dev.json"

        config = json.loads(
            path.read_text(encoding="utf-8")
        )

        config.update({
            "history_steps": 40,
            "insulin_history_scale": 0.05,
            "include_clock": True,
            "learned_action_min": 0.0,
            "learned_action_max": 0.1,
            "start_hour": 6,
        })

        self.env = GlucoseControlEnv(config)

    def tearDown(self):
        self.env.close()

    def test_environment_alignment(self):
        obs, _ = self.env.reset(
            seed=42,
            options={
                "patient_name": "adult#001",
                "episode_seed": 100000,
            },
        )

        self.assertEqual(obs.shape, (123,))

        np.testing.assert_allclose(
            obs[-2:],
            [1.0, 0.0],
            atol=1e-6,
        )

        action = np.array(
            [0.0],
            dtype=np.float32,
        )

        obs, _, _, _, info = self.env.step(action)

        expected_insulin = np.log1p(
            info["applied_insulin_rate"] / 0.05
        )

        self.assertAlmostEqual(
            float(obs[41]),
            expected_insulin,
            places=6,
        )

        phase = (
            2.0 * np.pi
            * (360.0 + self.env.sample_time)
            / 1440.0
        )

        np.testing.assert_allclose(
            obs[-2:],
            [np.sin(phase), np.cos(phase)],
            atol=1e-6,
        )

        self.assertEqual(obs[81], 1.0)

        self.assertTrue(
            self.env.observation_space.contains(obs)
        )


if __name__ == "__main__":
    unittest.main()
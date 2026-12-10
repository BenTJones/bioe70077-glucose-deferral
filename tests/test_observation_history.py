import json
import unittest
from pathlib import Path
import numpy as np
from src.agents.reference_controller import ReferenceController
from src.envs.observation_history import ObservationHistory
from src.envs.simglucose_env import GlucoseControlEnv

root = Path(__file__).resolve().parents[1]
class TestObservationHistory(unittest.TestCase):
    def setUp(self):
        self.history = ObservationHistory(
            history_steps=2
        )

    def test_reset_padding(self):
        obs = self.history.reset(120.0)
        expected = np.array([
            1.2, 1.2, 1.2,
            0.0, 0.0,
            0.0, 0.0
        ], dtype=np.float32)

        np.testing.assert_array_equal(
            obs,
            expected
        )

    def test_temporal_alignment(self):
        self.history.reset(120.0)
        obs = self.history.append(
            cgm=125.0,
            applied_insulin_rate=0.2
        )
        expected = np.array([
            1.25, 1.2, 1.2,
            np.log1p(0.2), 0.0,
            1.0, 0.0
        ], dtype=np.float32)
        np.testing.assert_allclose(
            obs,
            expected
        )

    def test_sliding_window(self):
        self.history.reset(120.0)
        self.history.append(125.0, 0.1)
        self.history.append(130.0, 0.2)
        obs = self.history.append(135.0, 0.3)

        expected = np.array([
            1.35, 1.3, 1.25,
            np.log1p(0.3),
            np.log1p(0.2),
            1.0, 1.0
        ], dtype=np.float32)

        np.testing.assert_allclose(
            obs,
            expected
        )

    def test_episode_reset_clears_history(self):
        self.history.reset(120.0)
        self.history.append(125.0, 0.1)
        self.history.append(130.0, 0.2)
        obs = self.history.reset(180.0)
        expected = np.array([
            1.8, 1.8, 1.8,
            0.0, 0.0,
            0.0, 0.0
        ], dtype=np.float32)
        np.testing.assert_array_equal(
            obs,
            expected
        )

    def test_observation_space(self):
        history = ObservationHistory(
            history_steps=20
        )
        obs = history.reset(150.0)
        self.assertEqual(obs.shape, (61,))
        self.assertEqual(obs.dtype, np.float32)
        self.assertTrue(
            history.observation_space.contains(obs)
        )
        obs = history.append(155.0, 0.1)
        self.assertTrue(
            history.observation_space.contains(obs)
        )

    def test_requires_reset(self):
        with self.assertRaises(RuntimeError):
            self.history.get_observation()
            
        with self.assertRaises(RuntimeError):
            self.history.append(120.0, 0.1)

    def test_invalid_history_length(self):
        for value in [0, -1, 1.5, True]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    ObservationHistory(value)

    def test_invalid_values(self):
        self.history.reset(120.0)
        previous = self.history.get_observation()
        invalid = [
            (np.nan, 0.1),
            (np.inf, 0.1),
            (-1.0, 0.1),
            (1001.0, 0.1),
            (120.0, np.nan),
            (120.0, np.inf),
            (120.0, -0.1)
        ]

        for cgm, insulin in invalid:
            with self.subTest(cgm=cgm, insulin=insulin):
                with self.assertRaises(ValueError):
                    self.history.append(cgm, insulin)

        np.testing.assert_array_equal(
            previous,
            self.history.get_observation()
        )

    def test_returned_observation_is_independent(self):
        obs = self.history.reset(120.0)
        obs[:] = 0.0
        current = self.history.get_observation()
        self.assertAlmostEqual(
            float(current[0]),
            1.2,
            places=6
        )


class TestEnvironmentHistory(unittest.TestCase):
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

        self.n = self.config["history_steps"]

    def tearDown(self):
        self.env.close()

    def test_environment_reset(self):
        obs, _ = self.env.reset(
            seed=42,
            options=self.options
        )

        raw_cgm = self.env.last_step.observation.CGM

        self.assertEqual(self.env.sample_time, 3.0)
        self.assertEqual(obs.shape, (3 * self.n + 1,))

        np.testing.assert_allclose(
            obs[:self.n + 1],
            raw_cgm / 100.0
        )

        np.testing.assert_array_equal(
            obs[self.n + 1:],
            np.zeros(2 * self.n)
        )

    def test_standard_action_alignment(self):
        initial, _ = self.env.reset(
            seed=42,
            options=self.options
        )

        action = np.array(
            [-1.0],
            dtype=np.float32
        )

        obs, _, _, _, info = self.env.step(action)

        expected_cgm = (
            self.env.last_step.observation.CGM / 100.0
        )

        expected_insulin = np.log1p(
            info["applied_insulin_rate"]
        )

        self.assertAlmostEqual(
            float(obs[0]),
            expected_cgm,
            places=6
        )

        self.assertEqual(
            obs[1],
            initial[0]
        )

        self.assertAlmostEqual(
            float(obs[self.n + 1]),
            expected_insulin,
            places=6
        )

        expected_mask = np.zeros(self.n)
        expected_mask[0] = 1.0

        np.testing.assert_array_equal(
            obs[-self.n:],
            expected_mask
        )

    def test_reference_action_alignment(self):
        self.env.reset(
            seed=42,
            options=self.options
        )

        reference = ReferenceController()
        reference.reset()

        action = reference.predict_from_step(
            self.env.last_step
        )

        obs, _, _, _, info = self.env.step_native(action)

        expected_insulin = np.log1p(
            info["applied_insulin_rate"]
        )

        self.assertAlmostEqual(
            float(obs[self.n + 1]),
            expected_insulin,
            places=6
        )

        expected_mask = np.zeros(self.n)
        expected_mask[0] = 1.0

        np.testing.assert_array_equal(
            obs[-self.n:],
            expected_mask
        )

        self.assertTrue(
            self.env.observation_space.contains(obs)
        )


if __name__ == "__main__":
    unittest.main()
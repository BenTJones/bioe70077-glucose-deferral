import json
import unittest
from pathlib import Path
import numpy as np
from src.envs.action_mapping import ActionMapping
from src.envs.simglucose_env import GlucoseControlEnv


root = Path(__file__).resolve().parents[1]


class TestExponentialMapping(unittest.TestCase):

    def test_legacy_affine_equivalence(self):
        mapping = ActionMapping(0.0, 0.1)

        for z in np.linspace(-1, 1, 101):
            expected = ((float(z) + 1.0) / 2.0) * 0.1
            self.assertEqual(mapping.to_rate([z]), expected)

    def test_exponential_round_trip(self):
        mapping = ActionMapping(0.0, 0.3, curvature=4.0)

        for z in np.linspace(-1, 1, 101):
            rate = mapping.to_rate([z])
            recovered = mapping.from_rate(rate)

            self.assertEqual(recovered.dtype, np.float32)
            self.assertEqual(recovered.shape, (1,))
            self.assertAlmostEqual(
                float(recovered[0]), float(z), places=6
            )

    def test_exponential_native_action(self):
        mapping = ActionMapping(0.0, 0.3, curvature=4.0)

        for z in (-1.0, 0.0, 1.0):
            native = mapping.to_native([z])

            self.assertEqual(native.basal, mapping.to_rate([z]))
            self.assertEqual(native.bolus, 0.0)

    def test_invalid_curvature(self):
        for curvature in (-1.0, np.nan, np.inf, 21.0):
            with self.subTest(curvature=curvature):
                with self.assertRaises(ValueError):
                    ActionMapping(0.0, 0.3, curvature=curvature)

    def test_invalid_actions(self):
        mapping = ActionMapping(0.0, 0.3, curvature=4.0)

        for action in ([np.nan], [1.1], [-1.1], [], [0, 0], 0.0):
            with self.assertRaises(ValueError):
                mapping.to_rate(action)

    def test_nonlinear_aggregation(self):
        mapping = ActionMapping(0.0, 0.3, curvature=4.0)
        actions = [-0.8, 0.1, 0.5]

        mapped_mean = mapping.to_rate([np.mean(actions)])

        mean_mapped = np.mean([
            mapping.to_rate([z]) for z in actions
        ])

        self.assertGreater(mean_mapped, mapped_mean)


class TestExponentialEnvironment(unittest.TestCase):

    def setUp(self):
        path = root / "configs/exp_1_environment.json"

        self.config = json.loads(
            path.read_text(encoding="utf-8")
        )

        self.config["partition"] = "train"

        self.options = {
            "patient_name": "adult#001",
            "episode_seed": 100000,
        }

    def make_env(self, **overrides):
        config = dict(self.config)
        config.update(overrides)

        env = GlucoseControlEnv(config)
        self.addCleanup(env.close)

        return env

    def reset_env(self, env):
        return env.reset(seed=42, options=self.options)

    def test_default_affine_replay(self):
        old = self.make_env()
        explicit = self.make_env(
            learned_action_curvature=0.0
        )

        first, _ = self.reset_env(old)
        second, _ = self.reset_env(explicit)

        np.testing.assert_array_equal(first, second)

        for z in (-0.5, 0.0, 0.2, -0.2):
            action = np.array([z], dtype=np.float32)

            first = old.step(action)
            second = explicit.step(action)

            np.testing.assert_array_equal(first[0], second[0])

            self.assertEqual(first[1:4], second[1:4])

            for key in (
                "bg", "meal", "requested_basal",
                "applied_insulin_rate",
            ):
                self.assertEqual(first[4][key], second[4][key])

    def test_exponential_mapped_native_equivalence(self):
        env = self.make_env(
            learned_action_max=0.3,
            learned_action_curvature=4.0,
        )

        action = np.array([0.25], dtype=np.float32)

        native = env.action_mapping.to_native(action)

        self.reset_env(env)
        first = env.step(action)

        self.reset_env(env)
        second = env.step_native(native)

        np.testing.assert_array_equal(first[0], second[0])
        self.assertEqual(first[1:4], second[1:4])

        self.assertEqual(
            first[4]["applied_insulin_rate"],
            second[4]["applied_insulin_rate"],
        )

    def test_expanded_upper_endpoint(self):
        env = self.make_env(
            learned_action_max=0.3,
            learned_action_curvature=4.0,
        )

        self.reset_env(env)

        _, _, _, _, info = env.step(
            np.array([1.0], dtype=np.float32)
        )

        self.assertAlmostEqual(
            info["requested_basal"], 0.3
        )

        self.assertAlmostEqual(
            info["applied_insulin_rate"], 0.3
        )

        self.assertEqual(info["requested_bolus"], 0.0)


if __name__ == "__main__":
    unittest.main()
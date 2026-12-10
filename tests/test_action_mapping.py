import json
from pathlib import Path
from simglucose.controller.base import Action
from src.agents.reference_controller import ReferenceController
from src.envs.simglucose_env import GlucoseControlEnv
import unittest
import numpy as np
from src.envs.action_mapping import ActionMapping


class TestActionMapping(unittest.TestCase):
    def setUp(self):
        self.mapping = ActionMapping(
            minimum=2.0,
            maximum=6.0
        )

    def test_lower_endpoint(self):
        self.assertEqual(
            self.mapping.to_rate([-1.0]),
            2.0
        )

    def test_upper_endpoint(self):
        self.assertEqual(
            self.mapping.to_rate([1.0]),
            6.0
        )

    def test_midpoint(self):
        self.assertEqual(
            self.mapping.to_rate([0.0]),
            4.0
        )

    def test_monotonicity(self):
        actions = np.linspace(-1.0, 1.0, 101)

        rates = [
            self.mapping.to_rate([z])
            for z in actions
        ]

        self.assertTrue(
            np.all(np.diff(rates) > 0)
        )

    def test_inverse_mapping(self):
        for rate in np.linspace(2.0, 6.0, 101):
            action = self.mapping.from_rate(rate)

            recovered = self.mapping.to_rate(action)

            self.assertAlmostEqual(
                recovered,
                rate,
                places=6
            )

    def test_native_action(self):
        action = self.mapping.to_native([0.0])

        self.assertEqual(action.basal, 4.0)
        self.assertEqual(action.bolus, 0.0)

    def test_invalid_actions(self):
        invalid = [
            [np.nan],
            [np.inf],
            [-np.inf],
            [-1.1],
            [1.1],
            [],
            [0.0, 0.0],
            0.0
        ]

        for action in invalid:
            with self.subTest(action=action):
                with self.assertRaises(ValueError):
                    self.mapping.to_rate(action)

    def test_invalid_rates(self):
        for rate in [
            1.0,
            7.0,
            np.nan,
            np.inf
        ]:
            with self.subTest(rate=rate):
                with self.assertRaises(ValueError):
                    self.mapping.from_rate(rate)

    def test_invalid_bounds(self):
        invalid = [
            (-1.0, 1.0),
            (1.0, 1.0),
            (2.0, 1.0),
            (0.0, np.inf),
            (np.nan, 1.0)
        ]

        for lower, upper in invalid:
            with self.subTest(
                lower=lower,
                upper=upper
            ):
                with self.assertRaises(ValueError):
                    ActionMapping(lower, upper)

    def test_ensemble_mean_equivalence(self):
        actions = np.array([
            -0.8, 0.1, 0.5
        ])

        mapped_mean = self.mapping.to_rate([
            actions.mean()
        ])

        mean_mapped = np.mean([
            self.mapping.to_rate([z])
            for z in actions
        ])

        self.assertAlmostEqual(
            mapped_mean,
            mean_mapped,
            places=12
        )

    def test_disagreement_proportionality(self):
        actions = np.array([
            -0.8, 0.1, 0.5
        ])

        rates = np.array([
            self.mapping.to_rate([z])
            for z in actions
        ])

        factor = (
            self.mapping.maximum
            - self.mapping.minimum
        ) / 2.0

        self.assertAlmostEqual(
            rates.std(ddof=1),
            factor * actions.std(ddof=1),
            places=12
        )

    def test_action_space(self):
        space = self.mapping.action_space

        self.assertEqual(space.shape, (1,))
        self.assertEqual(space.dtype, np.float32)

        self.assertTrue(
            space.contains(
                np.array(
                    [-1.0],
                    dtype=np.float32
                )
            )
        )

        self.assertTrue(
            space.contains(
                np.array(
                    [1.0],
                    dtype=np.float32
                )
            )
        )


class TestEnvironmentActionMapping(unittest.TestCase):

    def setUp(self):
        root = Path(__file__).resolve().parents[1]

        self.config = json.loads(
            (
                root / "configs/glucose_env_dev.json"
            ).read_text(encoding="utf-8")
        )

        self.env = GlucoseControlEnv(self.config)

        self.options = {
            "patient_name": "adult#001",
            "episode_seed": 100000
        }

    def tearDown(self):
        self.env.close()

    def reset_env(self):
        return self.env.reset(
            seed=42,
            options=self.options
        )

    def test_environment_action_space(self):
        space = self.env.action_space

        self.assertEqual(space.shape, (1,))
        self.assertEqual(space.dtype, np.float32)

        np.testing.assert_array_equal(
            space.low,
            [-1.0]
        )

        np.testing.assert_array_equal(
            space.high,
            [1.0]
        )

    def test_zero_delivery_equivalence(self):
        self.reset_env()

        standard = self.env.step(
            np.array([-1.0], dtype=np.float32)
        )

        self.reset_env()

        native = self.env.step_native(
            Action(basal=0.0, bolus=0.0)
        )

        np.testing.assert_array_equal(
            standard[0],
            native[0]
        )

        self.assertEqual(
            standard[1:4],
            native[1:4]
        )

        for key in [
            "bg",
            "meal",
            "requested_basal",
            "requested_bolus",
            "applied_insulin_rate"
        ]:
            self.assertEqual(
                standard[4][key],
                native[4][key]
            )

    def test_mapped_native_equivalence(self):
        mapping = self.env.action_mapping

        action = mapping.from_rate(
            mapping.minimum
        )

        native_action = mapping.to_native(action)

        self.reset_env()
        standard = self.env.step(action)

        self.reset_env()
        native = self.env.step_native(native_action)

        np.testing.assert_array_equal(
            standard[0],
            native[0]
        )

        self.assertEqual(
            standard[1:4],
            native[1:4]
        )

        self.assertEqual(
            standard[4]["applied_insulin_rate"],
            native[4]["applied_insulin_rate"]
        )

    def test_reference_bypasses_mapping(self):
        self.reset_env()

        reference = ReferenceController()
        reference.reset()

        action = reference.predict_from_step(
            self.env.last_step
        )

        _, _, _, _, info = (
            self.env.step_native(action)
        )

        self.assertEqual(
            info["requested_basal"],
            action.basal
        )

        self.assertEqual(
            info["requested_bolus"],
            action.bolus
        )

    def test_invalid_normalised_actions(self):
        self.reset_env()

        for action in [
            [1.1],
            [-1.1],
            [np.nan],
            [np.inf],
            [0.0, 0.0]
        ]:
            with self.subTest(action=action):
                with self.assertRaises(ValueError):
                    self.env.step(action)

        self.assertEqual(
            self.env.elapsed_minutes,
            0
        )

    def test_invalid_configured_bounds(self):
        invalid = [
            (-1.0, 1.0),
            (1.0, 1.0),
            (0.0, np.inf),
            (0.0, self.env.max_basal + 1.0)
        ]

        for lower, upper in invalid:
            config = dict(self.config)

            config["learned_action_min"] = lower
            config["learned_action_max"] = upper

            with self.subTest(
                lower=lower,
                upper=upper
            ):
                with self.assertRaises(ValueError):
                    GlucoseControlEnv(config)

if __name__ == "__main__":
    unittest.main()
import unittest
from types import SimpleNamespace
import numpy as np
from gymnasium import spaces
from src.agents.ensemble import (
    PolicyEnsemble,
    EnsembleController,
)
from src.envs.action_mapping import ActionMapping

class MockPolicy:
    def __init__(
        self,
        action,
        observation_size=61,
    ):
        self.action = np.asarray(
            action,
            dtype=np.float32,
        )

        self.observation_space = spaces.Box(
            low=0.0,
            high=10.0,
            shape=(observation_size,),
            dtype=np.float32,
        )

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32,
        )

        self.calls = []

    def predict(
        self,
        observation,
        deterministic=False,
    ):
        self.calls.append({
            "observation": observation.copy(),
            "deterministic": deterministic,
        })

        return self.action.copy(), None

class TestPolicyEnsemble(unittest.TestCase):
    def setUp(self):
        self.observation = np.zeros(
            61,
            dtype=np.float32,
        )

    @staticmethod
    def build(values):
        return PolicyEnsemble([
            MockPolicy([value])
            for value in values
        ])

    def test_mean_action(self):
        ensemble = self.build([
            -0.5, 0.0, 0.5
        ])

        result = ensemble.predict(
            self.observation
        )

        self.assertAlmostEqual(
            result.mean_action,
            0.0,
        )

    def test_sample_standard_deviation(self):
        ensemble = self.build([
            -0.5, 0.0, 0.5
        ])

        result = ensemble.predict(
            self.observation
        )

        self.assertAlmostEqual(
            result.disagreement,
            0.5,
        )

    def test_identical_predictions(self):
        ensemble = self.build([
            -0.5, -0.5, -0.5
        ])

        result = ensemble.predict(
            self.observation
        )

        self.assertEqual(
            result.disagreement,
            0.0,
        )

    def test_member_action_order(self):
        ensemble = self.build([
            -0.5, 0.25, 1.0
        ])

        result = ensemble.predict(
            self.observation
        )

        self.assertEqual(
            result.member_actions,
            (-0.5, 0.25, 1.0),
        )

    def test_saturated_members(self):
        ensemble = self.build([
            -1.0, 0.0, 1.0
        ])

        result = ensemble.predict(
            self.observation
        )

        self.assertEqual(
            result.saturated_members,
            2,
        )

    def test_mean_action_bounds(self):
        ensemble = self.build([
            -1.0, -1.0, -1.0
        ])

        result = ensemble.predict(
            self.observation
        )

        self.assertEqual(
            result.mean_action,
            -1.0,
        )

        ensemble = self.build([
            1.0, 1.0, 1.0
        ])

        result = ensemble.predict(
            self.observation
        )

        self.assertEqual(
            result.mean_action,
            1.0,
        )

    def test_same_observation_all_members(self):
        ensemble = self.build([
            -0.5, 0.0, 0.5
        ])

        ensemble.predict(
            self.observation
        )

        for model in ensemble.models:
            self.assertEqual(
                len(model.calls),
                1,
            )

            self.assertTrue(
                model.calls[0]["deterministic"]
            )

            np.testing.assert_array_equal(
                model.calls[0]["observation"],
                self.observation,
            )

    def test_repeated_prediction(self):
        ensemble = self.build([
            -0.5, 0.0, 0.5
        ])

        first = ensemble.predict(
            self.observation
        )

        second = ensemble.predict(
            self.observation
        )

        self.assertEqual(first, second)

    def test_action_array(self):
        ensemble = self.build([
            0.0, 0.5
        ])

        result = ensemble.predict(
            self.observation
        )

        action = result.as_action()

        self.assertEqual(action.shape, (1,))
        self.assertEqual(action.dtype, np.float32)

        np.testing.assert_array_equal(
            action,
            [0.25],
        )

    def test_insufficient_members(self):
        with self.assertRaises(ValueError):
            self.build([0.0])

        with self.assertRaises(ValueError):
            self.build([])

    def test_duplicate_instance(self):
        model = MockPolicy([0.0])

        with self.assertRaises(ValueError):
            PolicyEnsemble([model, model])

    def test_mismatched_observation_space(self):
        with self.assertRaises(ValueError):
            PolicyEnsemble([
                MockPolicy([0.0], 61),
                MockPolicy([0.0], 123),
            ])

    def test_mismatched_action_space(self):
        first = MockPolicy([0.0])
        second = MockPolicy([0.0])

        second.action_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32,
        )

        with self.assertRaises(ValueError):
            PolicyEnsemble([first, second])

    def test_invalid_member_actions(self):
        for value in [np.nan, np.inf, -1.1, 1.1]:
            with self.subTest(value=value):
                ensemble = self.build([
                    0.0, value
                ])

                with self.assertRaises(ValueError):
                    ensemble.predict(
                        self.observation
                    )

    def test_invalid_member_action_shape(self):
        ensemble = PolicyEnsemble([
            MockPolicy([0.0]),
            MockPolicy([0.0, 0.5]),
        ])

        with self.assertRaises(ValueError):
            ensemble.predict(
                self.observation
            )

    def test_invalid_observation(self):
        ensemble = self.build([
            0.0, 0.5
        ])

        with self.assertRaises(ValueError):
            ensemble.predict(
                np.zeros(123)
            )

class TestEnsembleController(unittest.TestCase):
    def setUp(self):
        self.ensemble = PolicyEnsemble([
            MockPolicy([-0.5]),
            MockPolicy([0.5]),
        ])

        self.controller = EnsembleController(
            self.ensemble
        )

        mapping = ActionMapping(
            minimum=0.0,
            maximum=0.1,
        )

        self.env = SimpleNamespace(
            observation_space=(
                self.ensemble.observation_space
            ),
            action_space=mapping.action_space,
            action_mapping=mapping,
        )

        self.observation = np.zeros(
            61,
            dtype=np.float32,
        )

    def test_native_action_conversion(self):
        action = self.controller.predict(
            self.observation,
            self.env,
        )

        self.assertAlmostEqual(
            action.basal,
            0.05,
        )

        self.assertEqual(
            action.bolus,
            0.0,
        )

    def test_prediction_recorded(self):
        self.controller.predict(
            self.observation,
            self.env,
        )

        self.assertIsNotNone(
            self.controller.last_prediction
        )

    def test_reset_clears_prediction(self):
        self.controller.predict(
            self.observation,
            self.env,
        )

        self.controller.reset()

        self.assertIsNone(
            self.controller.last_prediction
        )

    def test_environment_mismatch(self):
        self.env.observation_space = spaces.Box(
            low=0.0,
            high=10.0,
            shape=(123,),
            dtype=np.float32,
        )

        with self.assertRaises(ValueError):
            self.controller.predict(
                self.observation,
                self.env,
            )

if __name__ == "__main__":
    unittest.main()
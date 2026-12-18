import json
import unittest
from pathlib import Path
import numpy as np
from src.agents.reference_controller import ReferenceController
from src.envs.patient_calibration import (
    nominal_basal_from_patient,
    patient_relative_mapping,
)
from src.envs.simglucose_env import GlucoseControlEnv

root = Path(__file__).resolve().parents[1]


class TestPatientRelativeMapping(unittest.TestCase):

    def test_relative_endpoints(self):

        mapping = patient_relative_mapping(
            nominal_basal=0.025,
            absolute_maximum=0.1,
        )

        self.assertAlmostEqual(mapping.to_rate([-1]), 0.0)
        self.assertAlmostEqual(mapping.to_rate([0]), 0.025)
        self.assertAlmostEqual(mapping.to_rate([1]), 0.05)

    def test_inverse_midpoint(self):

        mapping = patient_relative_mapping(0.025, 0.1)

        np.testing.assert_array_equal(
            mapping.from_rate(0.025),
            np.array([0.0], dtype=np.float32),
        )

    def test_ceiling_guard(self):

        with self.assertRaises(ValueError):
            patient_relative_mapping(0.06, 0.1)

    def test_invalid_settings(self):

        for basal in (0.0, -1.0, np.nan, np.inf):

            with self.assertRaises(ValueError):
                patient_relative_mapping(basal, 0.1)


class TestPatientRelativeEnvironment(unittest.TestCase):

    def setUp(self):

        self.config = json.loads(
            (
                root / "configs/exp_1_environment.json"
            ).read_text(encoding="utf-8")
        )

        self.config["partition"] = "train"

    def make_env(self, **overrides):

        config = dict(self.config)
        config.update(overrides)

        env = GlucoseControlEnv(config)
        self.addCleanup(env.close)

        return env

    def reset(self, env, patient, seed=100000):

        return env.reset(
            seed=42,
            options={
                "patient_name": patient,
                "episode_seed": seed,
            },
        )

    def test_matches_reference_nominal_basal(self):

        env = self.make_env(
            learned_action_mode="patient_relative"
        )

        reference = ReferenceController()

        for patient in env.patients:

            self.reset(env, patient)

            reference.reset()

            native = reference.predict_from_step(
                env.last_step
            )

            self.assertEqual(native.bolus, 0.0)

            self.assertAlmostEqual(
                env.nominal_basal,
                native.basal,
                places=12,
            )

    def test_patient_switching(self):

        env = self.make_env(
            learned_action_mode="patient_relative"
        )

        for patient in (
            "adult#001",
            "adult#002",
            "adult#001",
        ):

            self.reset(env, patient)

            expected = nominal_basal_from_patient(
                env.sim.patient
            )

            self.assertAlmostEqual(
                env.action_mapping.to_rate([0.0]),
                expected,
                places=12,
            )

            self.assertEqual(
                env.action_space.shape,
                (1,),
            )

    def test_setting_independent_of_scenario(self):

        env = self.make_env(
            learned_action_mode="patient_relative"
        )

        self.reset(env, "adult#001", 100000)
        first = env.nominal_basal

        self.reset(env, "adult#001", 100001)
        second = env.nominal_basal

        self.assertEqual(first, second)

    def test_nominal_action_accounting(self):

        env = self.make_env(
            learned_action_mode="patient_relative"
        )

        self.reset(env, "adult#001")

        expected = env.nominal_basal

        _, _, _, _, info = env.step(
            np.array([0.0], dtype=np.float32)
        )

        self.assertAlmostEqual(
            info["requested_basal"],
            expected,
            places=12,
        )

        self.assertEqual(
            info["requested_bolus"], 0.0
        )

        self.assertEqual(
            info["applied_insulin_rate"],
            info["applied_basal"],
        )

    def test_absolute_default_preserved(self):

        env = self.make_env()

        self.reset(env, "adult#001")

        self.assertIsNone(env.nominal_basal)

        self.assertAlmostEqual(
            env.action_mapping.to_rate([0.0]),
            0.05,
        )

    def test_closed_environment_rejects_action(self):

        env = self.make_env(
            learned_action_mode="patient_relative"
        )

        self.reset(env, "adult#001")
        env.close()

        self.assertIsNone(env.nominal_basal)

        with self.assertRaises(RuntimeError):
            env.step([0.0])

    def test_exponential_combination_rejected(self):

        with self.assertRaises(ValueError):

            self.make_env(
                learned_action_mode="patient_relative",
                learned_action_curvature=4.0,
            )


if __name__ == "__main__":
    unittest.main()
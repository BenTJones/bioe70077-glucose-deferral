import copy
import unittest
import numpy as np
from scripts.train_glucose import (
    load_experiment,
    root,
)
from src.envs.development_eval_env import (
    DevelopmentEvaluationEnv,
)

class TestDevelopmentEvaluationEnv(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        _, config, _ = load_experiment(
            root / "configs/exp_1_members/E01_M01.json"
        )

        cls.config = copy.deepcopy(config)
        cls.config["partition"] = "validation"

        cls.config.pop(
            "training_patient",
            None,
        )

    def make_env(self):
        env = DevelopmentEvaluationEnv(
            self.config,
            patient_name="adult#001",
        )

        self.addCleanup(env.close)

        return env

    def test_valid_development_episode(self):
        env = self.make_env()

        observation, info = env.reset(
            seed=42,
            options={
                "patient_name": "adult#001",
                "episode_seed": 200000,
            },
        )

        self.assertEqual(
            info["patient_name"],
            "adult#001",
        )

        self.assertEqual(
            info["episode_seed"],
            200000,
        )

        self.assertEqual(
            observation.shape,
            (61,),
        )

        self.assertEqual(
            env.patients,
            ("adult#001",),
        )

    def test_deterministic_reset(self):
        env = self.make_env()

        options = {
            "patient_name": "adult#001",
            "episode_seed": 200000,
        }

        first, info_first = env.reset(
            seed=42,
            options=options,
        )

        second, info_second = env.reset(
            seed=42,
            options=options,
        )

        np.testing.assert_array_equal(
            first,
            second,
        )

        self.assertEqual(
            info_first["component_seeds"],
            info_second["component_seeds"],
        )

    def test_training_and_test_scenarios_rejected(self):
        env = self.make_env()

        for episode_seed in (100000, 300000):
            with self.subTest(seed=episode_seed):
                with self.assertRaises(ValueError):
                    env.reset(
                        seed=42,
                        options={
                            "patient_name": "adult#001",
                            "episode_seed": episode_seed,
                        },
                    )

    def test_non_training_patients_rejected(self):
        for patient in (
            "adult#003",
            "adult#004",
            "adolescent#001",
            "child#001",
        ):
            with self.subTest(patient=patient):
                with self.assertRaises(ValueError):
                    DevelopmentEvaluationEnv(
                        self.config,
                        patient_name=patient,
                    )

    def test_explicit_reset_required(self):
        env = self.make_env()

        with self.assertRaises(ValueError):
            env.reset(seed=42)

        with self.assertRaises(ValueError):
            env.reset(
                seed=42,
                options={
                    "patient_name": "adult#001",
                },
            )

    def test_training_partition_rejected(self):
        config = copy.deepcopy(self.config)

        config["partition"] = "train"

        with self.assertRaises(ValueError):
            DevelopmentEvaluationEnv(
                config,
                patient_name="adult#001",
            )

    def test_training_interface_disabled(self):
        env = self.make_env()

        with self.assertRaises(RuntimeError):
            env.step(
                np.zeros(1, dtype=np.float32)
            )

    def test_other_training_patient_rejected(self):
        env = self.make_env()

        with self.assertRaises(ValueError):
            env.reset(
                seed=42,
                options={
                    "patient_name": "adult#002",
                    "episode_seed": 200000,
                },
            )


if __name__ == "__main__":
    unittest.main()
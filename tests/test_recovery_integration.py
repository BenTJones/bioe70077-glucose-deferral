import copy
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from scripts.train_glucose import (
    load_experiment,
    build_policy_kwargs,
    build_model,
    root,
)

from src.agents.history_lstm import (
    HistoryLSTMExtractor,
    history_to_sequence,
)

from src.envs.observation_history import ObservationHistory
from src.envs.simglucose_env import GlucoseControlEnv


BASE_CONFIG = (
    root / "configs/exp_1_members/E01_M01.json"
)


class TestRecoveryIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

        cls.experiment, cls.env_config, _ = (
            load_experiment(BASE_CONFIG)
        )

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def lstm_policy(self):
        policy = copy.deepcopy(
            self.experiment["training"]["policy"]
        )

        policy["architecture"] = "lstm_history"

        policy["lstm"] = {
            "history_steps": 20,
            "hidden_size": 16,
            "n_layers": 1,
        }

        return policy

    def test_original_policy_kwargs(self):
        policy = self.experiment["training"]["policy"]

        expected = {
            "net_arch": {
                "pi": policy["actor_layers"],
                "vf": policy["critic_layers"],
            },
            "activation_fn": torch.nn.Tanh,
            "log_std_init": policy["log_std_init"],
        }

        self.assertEqual(
            build_policy_kwargs(policy),
            expected,
        )

    def test_lstm_policy_kwargs(self):
        kwargs = build_policy_kwargs(
            self.lstm_policy()
        )

        self.assertIs(
            kwargs["features_extractor_class"],
            HistoryLSTMExtractor,
        )

        self.assertFalse(
            kwargs["share_features_extractor"]
        )

        self.assertEqual(
            kwargs["features_extractor_kwargs"],
            {
                "history_steps": 20,
                "hidden_size": 16,
                "n_layers": 1,
            },
        )

    def test_invalid_architecture(self):
        policy = self.lstm_policy()
        policy["architecture"] = "unknown"

        with self.assertRaises(ValueError):
            build_policy_kwargs(policy)

    def test_incompatible_history_rejected(self):
        experiment = copy.deepcopy(self.experiment)

        experiment["training"]["policy"] = (
            self.lstm_policy()
        )

        experiment["training"]["policy"]["lstm"][
            "history_steps"
        ] = 10

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "experiment.json"

            path.write_text(
                json.dumps(experiment),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError,
                "history lengths must match",
            ):
                load_experiment(path)

    def test_actual_observation_alignment(self):
        history = ObservationHistory(
            history_steps=2,
            insulin_scale=1.0,
            include_clock=False,
        )

        history.reset(100.0)

        history.append(
            cgm=120.0,
            applied_insulin_rate=0.02,
        )

        observation = history.append(
            cgm=140.0,
            applied_insulin_rate=0.03,
        )

        sequence = history_to_sequence(
            torch.from_numpy(
                observation
            ).unsqueeze(0),
            history_steps=2,
        )

        expected = torch.tensor(
            [[
                [1.0, 0.0, 0.0],
                [1.2, np.log1p(0.02), 1.0],
                [1.4, np.log1p(0.03), 1.0],
            ]],
            dtype=torch.float32,
        )

        torch.testing.assert_close(
            sequence,
            expected,
            atol=1e-7,
            rtol=1e-6,
        )

    def test_single_training_patient(self):
        original = GlucoseControlEnv(
            self.env_config
        )

        self.addCleanup(original.close)

        self.assertEqual(
            len(original.patients), 6
        )

        self.assertIn(
            "adult#001", original.patients
        )

        config = copy.deepcopy(self.env_config)

        config["training_patient"] = "adult#001"

        restricted = GlucoseControlEnv(config)

        self.addCleanup(restricted.close)

        self.assertEqual(
            restricted.patients,
            ("adult#001",),
        )

        for seed in (42, 43):
            observation, info = restricted.reset(
                seed=seed
            )

            self.assertEqual(
                info["patient_name"],
                "adult#001",
            )

            self.assertEqual(
                observation.shape, (61,)
            )

        with self.assertRaises(ValueError):
            restricted.reset(
                seed=42,
                options={
                    "patient_name": "adult#002"
                },
            )

        with self.assertRaises(ValueError):
            restricted.reset(
                seed=42,
                options={
                    "episode_seed": 300000
                },
            )

    def test_invalid_patient_restrictions(self):
        config = copy.deepcopy(self.env_config)

        config["training_patient"] = "adult#003"

        with self.assertRaisesRegex(
            ValueError,
            "outside the training partition",
        ):
            GlucoseControlEnv(config)

        config["partition"] = "validation"
        config["training_patient"] = "adult#004"

        with self.assertRaisesRegex(
            ValueError,
            "requires the training partition",
        ):
            GlucoseControlEnv(config)

    def test_both_models_accept_real_observations(self):
        config = copy.deepcopy(self.env_config)

        config["training_patient"] = "adult#001"

        env = GlucoseControlEnv(config)

        self.addCleanup(env.close)

        observation, _ = env.reset(
            seed=42,
            options={"episode_seed": 100000},
        )

        for architecture in ("mlp", "lstm_history"):
            with self.subTest(
                architecture=architecture
            ):
                training = copy.deepcopy(
                    self.experiment["training"]
                )

                if architecture == "lstm_history":
                    training["policy"] = (
                        self.lstm_policy()
                    )

                model = build_model(env, training)

                action, _ = model.predict(
                    observation,
                    deterministic=True,
                )

                self.assertEqual(
                    action.shape, (1,)
                )

                self.assertTrue(
                    np.isfinite(action).all()
                )

                self.assertTrue(
                    env.action_space.contains(action)
                )

                if architecture == "lstm_history":
                    self.assertIsInstance(
                        model.policy.pi_features_extractor,
                        HistoryLSTMExtractor,
                    )

                    self.assertIsNot(
                        model.policy.pi_features_extractor,
                        model.policy.vf_features_extractor,
                    )


if __name__ == "__main__":
    unittest.main()
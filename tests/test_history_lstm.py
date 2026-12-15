import tempfile
import unittest
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from torch import nn
from stable_baselines3 import PPO
from src.agents.history_lstm import (
    HistoryLSTMExtractor,
    history_to_sequence,
)

class ObservationTestEnv(gym.Env):

    def __init__(self):
        super().__init__()

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(61,),
            dtype=np.float32,
        )

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32,
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        return np.zeros(61, dtype=np.float32), {}

    def step(self, action):
        return (
            np.zeros(61, dtype=np.float32),
            0.0,
            False,
            False,
            {},
        )


class TestHistorySequence(unittest.TestCase):

    def test_chronological_alignment(self):
        observation = torch.tensor([[
            30.0, 20.0, 10.0,
            0.3, 0.2,
            1.0, 0.0,
        ]])

        result = history_to_sequence(
            observation,
            history_steps=2,
        )

        expected = torch.tensor([[
            [10.0, 0.0, 0.0],
            [20.0, 0.2, 0.0],
            [30.0, 0.3, 1.0],
        ]])

        torch.testing.assert_close(
            result,
            expected,
        )

    def test_reset_padding(self):
        observation = torch.cat([
            torch.full((1, 21), 1.2),
            torch.zeros((1, 40)),
        ], dim=1)

        sequence = history_to_sequence(
            observation,
        )

        self.assertEqual(
            sequence.shape,
            (1, 21, 3),
        )

        self.assertTrue(
            torch.all(sequence[:, :, 0] == 1.2)
        )

        self.assertTrue(
            torch.all(sequence[:, :, 1:] == 0)
        )

    def test_invalid_shape(self):
        with self.assertRaises(ValueError):
            history_to_sequence(
                torch.zeros((1, 60)),
            )


class TestHistoryLSTM(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(123)

        self.env = ObservationTestEnv()

        self.extractor = HistoryLSTMExtractor(
            self.env.observation_space,
            history_steps=20,
            hidden_size=16,
            n_layers=1,
        )

    def test_output_shape(self):
        observations = torch.zeros((8, 61))

        output = self.extractor(observations)

        self.assertEqual(
            output.shape,
            (8, 16),
        )

    def test_batch_independence(self):
        observations = torch.rand((2, 61))

        batched = self.extractor(observations)

        first = self.extractor(
            observations[:1]
        )

        second = self.extractor(
            observations[1:]
        )

        torch.testing.assert_close(
            batched[:1],
            first,
            atol=1e-6,
            rtol=1e-5,
        )

        torch.testing.assert_close(
            batched[1:],
            second,
            atol=1e-6,
            rtol=1e-5,
        )

    def test_gradients(self):
        observations = torch.rand((4, 61))

        output = self.extractor(observations)

        loss = output.square().mean()

        loss.backward()

        gradients = [
            parameter.grad
            for parameter in self.extractor.parameters()
        ]

        for gradient in gradients:
            self.assertIsNotNone(gradient)

            self.assertTrue(
                torch.isfinite(gradient).all()
            )

        self.assertTrue(
            any(
                gradient.abs().sum().item() > 0
                for gradient in gradients
            )
        )

    def test_sb3_checkpoint_compatibility(self):
        model = PPO(
            "MlpPolicy",
            self.env,
            n_steps=8,
            batch_size=4,
            device="cpu",
            seed=123,
            policy_kwargs={
                "features_extractor_class":
                    HistoryLSTMExtractor,
                "features_extractor_kwargs": {
                    "history_steps": 20,
                    "hidden_size": 16,
                    "n_layers": 1,
                },
                "share_features_extractor": False,
                "net_arch": {
                    "pi": [64, 64],
                    "vf": [64, 64],
                },
                "activation_fn": nn.Tanh,
            },
        )

        observation = np.linspace(
            0,
            1,
            61,
            dtype=np.float32,
        )

        before, _ = model.predict(
            observation,
            deterministic=True,
        )

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model"

            model.save(path)

            restored = PPO.load(
                path,
                device="cpu",
            )

            after, _ = restored.predict(
                observation,
                deterministic=True,
            )

        np.testing.assert_allclose(
            before,
            after,
            atol=1e-7,
            rtol=1e-6,
        )

        self.assertTrue(
            np.isfinite(after).all()
        )

        self.assertTrue(
            np.all(np.abs(after) <= 1)
        )


if __name__ == "__main__":
    unittest.main()
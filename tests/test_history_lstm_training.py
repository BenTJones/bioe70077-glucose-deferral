import unittest
import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from torch import nn
from stable_baselines3 import PPO
from src.agents.history_lstm import HistoryLSTMExtractor


class SyntheticHistoryEnv(gym.Env):

    def __init__(self):
        super().__init__()

        self.observation_space = spaces.Box(
            low=0,
            high=1,
            shape=(61,),
            dtype=np.float32,
        )

        self.action_space = spaces.Box(
            low=-1,
            high=1,
            shape=(1,),
            dtype=np.float32,
        )

        self.steps = 0

    def observation(self):
        return np.linspace(
            0.1,
            0.5 + 0.01 * self.steps,
            61,
            dtype=np.float32,
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.steps = 0

        return self.observation(), {}

    def step(self, action):
        self.steps += 1

        reward = -float(
            (action[0] - 0.25) ** 2
        )

        return (
            self.observation(),
            reward,
            False,
            self.steps >= 8,
            {},
        )


class TestLSTMTraining(unittest.TestCase):

    def test_ppo_updates_both_encoders(self):
        previous_threads = torch.get_num_threads()

        self.addCleanup(
            torch.set_num_threads,
            previous_threads,
        )

        torch.set_num_threads(1)

        env = SyntheticHistoryEnv()
        self.addCleanup(env.close)

        model = PPO(
            "MlpPolicy",
            env,
            n_steps=16,
            batch_size=8,
            n_epochs=2,
            learning_rate=3e-4,
            seed=123,
            device="cpu",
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

        actor = model.policy.pi_features_extractor
        critic = model.policy.vf_features_extractor

        self.assertIsNot(actor, critic)

        actor_before = [
            p.detach().clone()
            for p in actor.parameters()
        ]

        critic_before = [
            p.detach().clone()
            for p in critic.parameters()
        ]
        model.learn(total_timesteps=32)
        self.assertEqual(model.num_timesteps, 32)
        for name, before, encoder in [
            ("actor", actor_before, actor),
            ("critic", critic_before, critic),
        ]:
            with self.subTest(encoder=name):

                changes = [
                    (p.detach() - old).abs().max().item()
                    for p, old in zip(
                        encoder.parameters(),
                        before,
                    )
                ]

                self.assertGreater(max(changes), 0)

                for parameter in encoder.parameters():
                    self.assertTrue(
                        torch.isfinite(parameter).all()
                    )

                print(
                    f"{name} maximum parameter change: "
                    f"{max(changes):.8f}"
                )


if __name__ == "__main__":
    unittest.main()
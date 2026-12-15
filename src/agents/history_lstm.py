import torch
from torch import nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import (
    BaseFeaturesExtractor,
)
def history_to_sequence(observations, history_steps=20):
    expected_dim = 3 * history_steps + 1

    if observations.ndim != 2:
        raise ValueError("Expected batched observations")

    if observations.shape[1] != expected_dim:
        raise ValueError(
            f"Expected {expected_dim} features"
        )

    cgm_end = history_steps + 1
    insulin_end = cgm_end + history_steps

    cgm = observations[:, :cgm_end]

    insulin = observations[:, cgm_end:insulin_end]

    mask = observations[:, insulin_end:]

    padding = torch.zeros_like(cgm[:, :1])

    insulin = torch.cat(
        [insulin, padding],
        dim=1,
    )

    mask = torch.cat(
        [mask, padding],
        dim=1,
    )

    sequence = torch.stack(
        [cgm, insulin, mask],
        dim=-1,
    )

    return torch.flip(sequence, dims=(1,))


class HistoryLSTMExtractor(BaseFeaturesExtractor):

    def __init__(
        self,
        observation_space: spaces.Box,
        history_steps: int = 20,
        hidden_size: int = 16,
        n_layers: int = 1,
    ):
        if history_steps < 1:
            raise ValueError("Invalid history length")

        if hidden_size < 1 or n_layers < 1:
            raise ValueError("Invalid LSTM architecture")

        expected_dim = 3 * history_steps + 1

        if observation_space.shape != (expected_dim,):
            raise ValueError(
                "Observation space does not match "
                "history representation"
            )

        super().__init__(
            observation_space,
            features_dim=hidden_size,
        )

        self.history_steps = history_steps

        self.lstm = nn.LSTM(
            input_size=3,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            bidirectional=False,
        )

    def forward(self, observations):
        sequence = history_to_sequence(
            observations,
            self.history_steps,
        )

        _, (hidden, _) = self.lstm(sequence)

        return hidden[-1]
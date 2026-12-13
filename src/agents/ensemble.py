from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EnsemblePrediction:
    member_actions: tuple
    mean_action: float
    disagreement: float
    saturated_members: int

    def as_action(self):
        return np.array(
            [self.mean_action],
            dtype=np.float32,
        )


class PolicyEnsemble:
    def __init__(self, models):
        self.models = tuple(models)

        if len(self.models) < 2:
            raise ValueError(
                "At least two ensemble members required"
            )

        if len({id(model) for model in self.models}) != len(
            self.models
        ):
            raise ValueError(
                "Duplicate model instances"
            )

        self.observation_space = (
            self.models[0].observation_space
        )

        self.action_space = (
            self.models[0].action_space
        )

        if self.action_space.shape != (1,):
            raise ValueError(
                "Expected scalar action space"
            )

        if not (
            np.all(self.action_space.low == -1.0)
            and np.all(self.action_space.high == 1.0)
        ):
            raise ValueError(
                "Expected normalised action bounds"
            )

        for model in self.models:
            if model.observation_space != self.observation_space:
                raise ValueError(
                    "Member observation spaces differ"
                )

            if model.action_space != self.action_space:
                raise ValueError(
                    "Member action spaces differ"
                )

    @property
    def size(self):
        return len(self.models)

    def predict(self, observation):
        observation = np.asarray(
            observation,
            dtype=np.float32,
        )

        if not self.observation_space.contains(observation):
            raise ValueError(
                "Invalid ensemble observation"
            )

        actions = []

        for model in self.models:
            action, _ = model.predict(
                observation,
                deterministic=True,
            )

            action = np.asarray(
                action,
                dtype=np.float64,
            )

            if action.shape != (1,):
                raise ValueError(
                    "Invalid member action shape"
                )

            if not np.isfinite(action).all():
                raise ValueError(
                    "Non-finite member action"
                )

            value = float(action[0])

            if not -1.0 <= value <= 1.0:
                raise ValueError(
                    "Member action outside bounds"
                )

            actions.append(value)

        values = np.asarray(
            actions,
            dtype=np.float64,
        )

        return EnsemblePrediction(
            member_actions=tuple(actions),
            mean_action=float(np.mean(values)),
            disagreement=float(
                np.std(values, ddof=1)
            ),
            saturated_members=int(
                np.count_nonzero(
                    np.abs(values) == 1.0
                )
            ),
        )


class EnsembleController:
    def __init__(self, ensemble):
        self.ensemble = ensemble
        self.last_prediction = None

    def reset(self):
        self.last_prediction = None

    def predict(self, observation, env):
        if env.observation_space != self.ensemble.observation_space:
            raise ValueError(
                "Environment observation space mismatch"
            )

        if env.action_space != self.ensemble.action_space:
            raise ValueError(
                "Environment action space mismatch"
            )

        prediction = self.ensemble.predict(
            observation
        )

        self.last_prediction = prediction

        return env.action_mapping.to_native(
            prediction.as_action()
        )
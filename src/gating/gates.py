from dataclasses import dataclass
from numbers import Integral
import numpy as np

@dataclass(frozen=True)
class GateDecision:
    deferred: bool
    score: float | None


def validate_threshold(threshold):
    threshold = float(threshold)
    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite")
    return threshold


def observable_risk_score(observation):
    observation = np.asarray(
        observation,
        dtype=np.float64,
    )

    if observation.ndim != 1 or observation.size == 0:
        raise ValueError("Invalid observation shape")

    cgm = float(observation[0]) * 100.0
    if not np.isfinite(cgm) or not 0.0 <= cgm <= 1000.0:
        raise ValueError("Invalid observable CGM")

    return -cgm


class ConstantGate:
    def __init__(self, deferred):
        if not isinstance(deferred, bool):
            raise ValueError("Expected boolean decision")

        self.deferred = deferred

    def reset(self):
        pass

    def decide(self, observation, prediction):
        return GateDecision(
            deferred=self.deferred,
            score=None,
        )


class DisagreementGate:
    def __init__(self, threshold):
        self.threshold = validate_threshold(
            threshold
        )

        if self.threshold < 0:
            raise ValueError(
                "Disagreement threshold cannot be negative"
            )

    def reset(self):
        pass

    def decide(self, observation, prediction):
        score = float(prediction.disagreement)

        if not np.isfinite(score) or score < 0:
            raise ValueError("Invalid disagreement score")

        return GateDecision(
            deferred=score > self.threshold,
            score=score,
        )


class RandomGate:
    def __init__(self, probability, seed):
        self.probability = float(probability)

        if (
            not np.isfinite(self.probability)
            or not 0.0 <= self.probability <= 1.0
        ):
            raise ValueError("Invalid deferral probability")

        if (
            isinstance(seed, bool)
            or not isinstance(seed, Integral)
            or seed < 0
        ):
            raise ValueError("Invalid random gate seed")

        self.seed = int(seed)
        self.rng = None

    def reset(self):
        self.rng = np.random.default_rng(
            self.seed
        )

    def decide(self, observation, prediction):
        if self.rng is None:
            raise RuntimeError(
                "Reset random gate before use"
            )

        draw = float(self.rng.random())

        return GateDecision(
            deferred=draw < self.probability,
            score=draw,
        )


class ObservableRiskGate:
    def __init__(self, threshold):
        self.threshold = validate_threshold(
            threshold
        )

    def reset(self):
        pass

    def decide(self, observation, prediction):
        score = observable_risk_score(
            observation
        )

        return GateDecision(
            deferred=score > self.threshold,
            score=score,
        )
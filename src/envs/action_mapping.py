import numpy as np
from gymnasium import spaces
from simglucose.controller.base import Action
from src.envs.action_transform import ActionTransform

class ActionMapping:
    def __init__(self, minimum, maximum, curvature=0.0):
        self.minimum = float(minimum)
        self.maximum = float(maximum)

        if not np.isfinite([
            self.minimum,
            self.maximum
        ]).all():
            raise ValueError("Action bounds must be finite")

        if self.minimum < 0:
            raise ValueError("Minimum rate cannot be negative")

        if self.maximum <= self.minimum:
            raise ValueError("Invalid action range")
        
        self.curvature = float(curvature)

        self.transform = ActionTransform(
            minimum=self.minimum,
            maximum=self.maximum,
            curvature=self.curvature,
        )

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32
        )

    def to_rate(self, action):
        action = np.asarray(
            action,
            dtype=np.float64
        )

        if action.shape != (1,):
            raise ValueError("Invalid action shape")

        if not np.isfinite(action).all():
            raise ValueError("Non-finite action")

        z = float(action[0])
        if not -1.0 <= z <= 1.0:
            raise ValueError("Action outside normalised range")

        if self.curvature != 0.0:
            return self.transform.to_rate(z)
        fraction = (z + 1.0) / 2.0

        return (
            self.minimum
            + fraction * (self.maximum - self.minimum)
        )

    def to_native(self, action):
        rate = self.to_rate(action)

        return Action(
            basal=rate,
            bolus=0.0
        )

    def from_rate(self, rate):
        rate = float(rate)

        if not np.isfinite(rate):
            raise ValueError("Non-finite rate")

        if not self.minimum <= rate <= self.maximum:
            raise ValueError("Rate outside learned bounds")

        if self.curvature != 0.0:
            return np.array(
                [self.transform.from_rate(rate)],
                dtype=np.float32,
            )

        fraction = (
            (rate - self.minimum)
            / (self.maximum - self.minimum)
        )

        return np.array(
            [2.0 * fraction - 1.0],
            dtype=np.float32
        )
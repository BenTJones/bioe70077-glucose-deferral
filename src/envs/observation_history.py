from collections import deque
import numpy as np
from gymnasium import spaces
class ObservationHistory:
    def __init__(self, history_steps):
        if (
            isinstance(history_steps, bool)
            or not isinstance(history_steps, int)
            or history_steps < 1
        ):
            raise ValueError("history_steps must be a positive integer")
        self.history_steps = history_steps
        self.cgm = deque(maxlen=history_steps + 1)
        self.insulin = deque(maxlen=history_steps)
        self.valid = deque(maxlen=history_steps)
        low = np.zeros(
            3 * history_steps + 1,
            dtype=np.float32
        )
        high = np.concatenate([
            np.full(history_steps + 1, 10.0),
            np.full(history_steps, np.inf),
            np.ones(history_steps)
        ]).astype(np.float32)
        
        self.observation_space = spaces.Box(
            low=low,
            high=high,
            dtype=np.float32
        )
        self.initialised = False

    @staticmethod
    def _validate_cgm(cgm):
        cgm = float(cgm)

        if not np.isfinite(cgm) or not 0 <= cgm <= 1000:
            raise ValueError("Invalid CGM measurement")

        return cgm

    @staticmethod
    def _validate_insulin(insulin):
        insulin = float(insulin)
        if not np.isfinite(insulin) or insulin < 0:
            raise ValueError("Invalid applied insulin rate")

        return insulin

    def reset(self, initial_cgm):
        initial_cgm = self._validate_cgm(initial_cgm)
        self.cgm.clear()
        self.insulin.clear()
        self.valid.clear()
        self.cgm.extend(
            [initial_cgm] * (self.history_steps + 1)
        )
        self.insulin.extend(
            [0.0] * self.history_steps
        )
        self.valid.extend(
            [0.0] * self.history_steps
        )
        self.initialised = True
        return self.get_observation()

    def append(self, cgm, applied_insulin_rate):
        if not self.initialised:
            raise RuntimeError("Reset history before appending")

        cgm = self._validate_cgm(cgm)
        applied_insulin_rate = self._validate_insulin(
            applied_insulin_rate
        )
        self.cgm.appendleft(cgm)
        self.insulin.appendleft(applied_insulin_rate)
        self.valid.appendleft(1.0)

        return self.get_observation()

    def get_observation(self):
        if not self.initialised:
            raise RuntimeError("Observation history not initialised")

        cgm = np.asarray(
            self.cgm,
            dtype=np.float64
        ) / 100.0

        insulin = np.log1p(
            np.asarray(
                self.insulin,
                dtype=np.float64
            )
        )

        valid = np.asarray(
            self.valid,
            dtype=np.float32
        )

        return np.concatenate([
            cgm,
            insulin,
            valid
        ]).astype(np.float32)
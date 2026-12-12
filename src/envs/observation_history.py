from collections import deque

import numpy as np
from gymnasium import spaces


class ObservationHistory:
    def __init__(
        self,
        history_steps,
        *,
        insulin_scale=1.0,
        include_clock=False,
    ):
        if (
            isinstance(history_steps, bool)
            or not isinstance(history_steps, int)
            or history_steps < 1
        ):
            raise ValueError(
                "history_steps must be a positive integer"
            )

        insulin_scale = float(insulin_scale)

        if not np.isfinite(insulin_scale) or insulin_scale <= 0:
            raise ValueError("Invalid insulin scale")

        if not isinstance(include_clock, bool):
            raise ValueError("include_clock must be boolean")

        self.history_steps = history_steps
        self.insulin_scale = insulin_scale
        self.include_clock = include_clock

        self.cgm = deque(maxlen=history_steps + 1)
        self.insulin = deque(maxlen=history_steps)
        self.valid = deque(maxlen=history_steps)

        low = np.zeros(
            3 * history_steps + 1,
            dtype=np.float32,
        )

        high = np.concatenate([
            np.full(history_steps + 1, 10.0),
            np.full(history_steps, np.inf),
            np.ones(history_steps),
        ]).astype(np.float32)

        if self.include_clock:
            low = np.concatenate([
                low,
                np.array([-1.0, -1.0], dtype=np.float32),
            ])

            high = np.concatenate([
                high,
                np.array([1.0, 1.0], dtype=np.float32),
            ])

        self.observation_space = spaces.Box(
            low=low,
            high=high,
            dtype=np.float32,
        )

        self.initialised = False
        self.clock_minutes = 0.0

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

    @staticmethod
    def _validate_clock(clock_minutes):
        clock_minutes = float(clock_minutes)

        if not np.isfinite(clock_minutes) or clock_minutes < 0:
            raise ValueError("Invalid clock time")

        return clock_minutes

    def reset(self, initial_cgm, *, clock_minutes=0.0):
        initial_cgm = self._validate_cgm(initial_cgm)

        clock_minutes = self._validate_clock(
            clock_minutes
        )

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

        self.clock_minutes = clock_minutes
        self.initialised = True

        return self.get_observation()

    def append(
        self,
        cgm,
        applied_insulin_rate,
        *,
        clock_minutes=None,
    ):
        if not self.initialised:
            raise RuntimeError(
                "Reset history before appending"
            )

        cgm = self._validate_cgm(cgm)

        applied_insulin_rate = self._validate_insulin(
            applied_insulin_rate
        )

        if self.include_clock and clock_minutes is None:
            raise ValueError("Clock time required")

        if clock_minutes is not None:
            clock_minutes = self._validate_clock(
                clock_minutes
            )

        self.cgm.appendleft(cgm)
        self.insulin.appendleft(applied_insulin_rate)
        self.valid.appendleft(1.0)

        if clock_minutes is not None:
            self.clock_minutes = clock_minutes

        return self.get_observation()

    def get_observation(self):
        if not self.initialised:
            raise RuntimeError(
                "Observation history not initialised"
            )

        cgm = np.asarray(
            self.cgm,
            dtype=np.float64,
        ) / 100.0

        insulin = np.log1p(
            np.asarray(
                self.insulin,
                dtype=np.float64,
            ) / self.insulin_scale
        )

        valid = np.asarray(
            self.valid,
            dtype=np.float32,
        )

        features = [cgm, insulin, valid]

        if self.include_clock:
            phase = (
                2.0 * np.pi
                * (self.clock_minutes % 1440.0)
                / 1440.0
            )

            features.append(
                np.array([
                    np.sin(phase),
                    np.cos(phase),
                ])
            )

        return np.concatenate(
            features
        ).astype(np.float32)
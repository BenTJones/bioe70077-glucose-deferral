import math
from numbers import Integral

def negative_risk_terminal(
    *,
    risk: float,
    completed_steps: int,
    horizon_steps: int,
    terminated: bool,
    gamma: float,
    risk_scale: float,)-> float:

    if not math.isfinite(risk) or risk < 0:
        raise ValueError("Risk must be finite and non-negative")

    if not math.isfinite(risk_scale) or risk_scale <= 0:
        raise ValueError("Risk scale must be finite and positive")

    if not math.isfinite(gamma) or not 0 < gamma <= 1:
        raise ValueError("Gamma must be in (0, 1]")

    if (
        not isinstance(horizon_steps, Integral)
        or isinstance(horizon_steps, bool)
        or horizon_steps <= 0
    ):
        raise ValueError("Horizon must be a positive integer")

    if (
        not isinstance(completed_steps, Integral)
        or isinstance(completed_steps, bool)
        or not 1 <= completed_steps <= horizon_steps
    ):
        raise ValueError("Invalid completed step count")

    cost = min(risk / risk_scale, 1.0)

    if not terminated:
        return -cost

    remaining_steps = horizon_steps - completed_steps

    if gamma == 1.0:
        remaining_cost = float(remaining_steps)
    else:
        remaining_cost = (
            gamma
            * -math.expm1(remaining_steps * math.log(gamma))
            / (1.0 - gamma)
        )

    return -(1.0 + remaining_cost)
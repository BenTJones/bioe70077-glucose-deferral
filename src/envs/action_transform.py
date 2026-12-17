import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ActionTransform:

    minimum: float
    maximum: float
    curvature: float = 0.0

    def __post_init__(self):

        if not all(math.isfinite(v) for v in (
            self.minimum,
            self.maximum,
            self.curvature,
        )):
            raise ValueError("Non-finite transformation parameter")

        if self.minimum < 0 or self.maximum <= self.minimum:
            raise ValueError("Invalid physical action range")

        if not 0 <= self.curvature <= 20:
            raise ValueError("Invalid curvature")

    @property
    def span(self):
        return self.maximum - self.minimum

    def to_rate(self, action):

        z = float(action)

        if not math.isfinite(z) or not -1 <= z <= 1:
            raise ValueError("Invalid normalised action")

        if z == -1:
            return self.minimum

        if z == 1:
            return self.maximum

        x = (z + 1) / 2

        if self.curvature == 0:
            fraction = x
        else:
            fraction = (
                math.expm1(self.curvature * x)
                / math.expm1(self.curvature)
            )

        return self.minimum + self.span * fraction

    def from_rate(self, rate):

        u = float(rate)

        if (
            not math.isfinite(u)
            or not self.minimum <= u <= self.maximum
        ):
            raise ValueError("Invalid physical action")

        if u == self.minimum:
            return -1.0

        if u == self.maximum:
            return 1.0

        fraction = (u - self.minimum) / self.span

        if self.curvature == 0:
            x = fraction
        else:
            x = (
                math.log1p(
                    fraction * math.expm1(self.curvature)
                )
                / self.curvature
            )

        return 2 * x - 1

    def derivative(self, action):

        z = float(action)

        if not math.isfinite(z) or not -1 <= z <= 1:
            raise ValueError("Invalid normalised action")

        if self.curvature == 0:
            return self.span / 2

        x = (z + 1) / 2

        return (
            self.span
            * self.curvature
            * math.exp(self.curvature * x)
            / (2 * math.expm1(self.curvature))
        )

    def match_initialisation(
        self,
        target_rate,
        target_local_sd,
    ):

        mean = self.from_rate(target_rate)

        if not -1 < mean < 1:
            raise ValueError("Initial target must be interior")

        if (
            not math.isfinite(target_local_sd)
            or target_local_sd <= 0
        ):
            raise ValueError("Invalid target exploration scale")

        std = target_local_sd / self.derivative(mean)

        return {
            "initial_action_rate": float(target_rate),
            "normalised_mean": mean,
            "log_std_init": math.log(std),
            "local_rate_sd": target_local_sd,
        }
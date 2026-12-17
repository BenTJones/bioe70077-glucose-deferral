import math
import unittest
from src.envs.action_transform import ActionTransform

class TestActionTransform(unittest.TestCase):

    def test_affine_equivalence(self):

        mapping = ActionTransform(0, 0.1, 0)

        for z in (-1, -0.5, 0, 0.5, 1):
            self.assertAlmostEqual(
                mapping.to_rate(z),
                0.1 * (z + 1) / 2,
            )

    def test_endpoints(self):

        for maximum in (0.1, 0.3):

            mapping = ActionTransform(0, maximum, 4)

            self.assertEqual(mapping.to_rate(-1), 0)
            self.assertEqual(mapping.to_rate(1), maximum)
            self.assertEqual(mapping.from_rate(0), -1)
            self.assertEqual(mapping.from_rate(maximum), 1)

    def test_monotonicity(self):

        mapping = ActionTransform(0, 0.3, 4)

        values = [
            mapping.to_rate(-1 + i / 50)
            for i in range(101)
        ]

        self.assertTrue(all(
            b > a
            for a, b in zip(values, values[1:])
        ))

    def test_inverse_round_trip(self):

        for curvature in (0, 4):

            mapping = ActionTransform(0, 0.3, curvature)

            for i in range(101):

                z = -1 + i / 50

                recovered = mapping.from_rate(
                    mapping.to_rate(z)
                )

                self.assertAlmostEqual(
                    recovered, z, places=10
                )

    def test_derivative(self):

        mapping = ActionTransform(0, 0.3, 4)

        epsilon = 1e-6

        for z in (-0.75, 0, 0.75):

            numerical = (
                mapping.to_rate(z + epsilon)
                - mapping.to_rate(z - epsilon)
            ) / (2 * epsilon)

            self.assertAlmostEqual(
                mapping.derivative(z),
                numerical,
                places=8,
            )

    def test_initialisation_matching(self):

        target_rate = 0.05
        target_sd = 0.05 * math.exp(-1)

        for maximum in (0.1, 0.3):
            for curvature in (0, 4):

                mapping = ActionTransform(
                    0, maximum, curvature
                )

                result = mapping.match_initialisation(
                    target_rate,
                    target_sd,
                )

                mean = result["normalised_mean"]

                std = math.exp(
                    result["log_std_init"]
                )

                self.assertAlmostEqual(
                    mapping.to_rate(mean),
                    target_rate,
                )

                self.assertAlmostEqual(
                    mapping.derivative(mean) * std,
                    target_sd,
                )

    def test_invalid_inputs(self):

        mapping = ActionTransform(0, 0.3, 4)

        for value in (-1.1, 1.1, math.nan, math.inf):

            with self.assertRaises(ValueError):
                mapping.to_rate(value)

        for value in (-0.01, 0.31, math.nan, math.inf):

            with self.assertRaises(ValueError):
                mapping.from_rate(value)

    def test_invalid_parameters(self):

        for parameters in (
            (0.1, 0.1, 4),
            (-0.1, 0.3, 4),
            (0, 0.3, -1),
            (0, math.inf, 4),
            (0, 0.3, math.nan),
        ):

            with self.assertRaises(ValueError):
                ActionTransform(*parameters)


if __name__ == "__main__":
    unittest.main()
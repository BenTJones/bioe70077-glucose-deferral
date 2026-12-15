import unittest
from scripts.analyse_rate_matching import interpolate_match

class TestRateMatching(unittest.TestCase):
    def test_linear_interpolation(self):
        value, status = interpolate_match(
            [5, 10, 20],
            [32, 27, 23],
            7.5,
        )

        self.assertEqual(status, "matched")
        self.assertAlmostEqual(value, 29.5)

    def test_exact_operating_point(self):
        value, status = interpolate_match(
            [5, 10, 20],
            [32, 27, 23],
            10,
        )

        self.assertEqual(status, "matched")
        self.assertAlmostEqual(value, 27.0)

    def test_extrapolation_rejected(self):
        for target in (4, 21):
            with self.subTest(target=target):
                self.assertEqual(
                    interpolate_match(
                        [5, 10, 20],
                        [32, 27, 23],
                        target,
                    ),
                    (None, "outside_common_support"),
                )

    def test_duplicate_rates_rejected(self):
        self.assertEqual(
            interpolate_match(
                [5, 10, 10],
                [32, 27, 23],
                8,
            ),
            (None, "nonmonotonic_or_duplicate"),
        )

    def test_nonmonotonic_rates_rejected(self):
        self.assertEqual(
            interpolate_match(
                [5, 15, 10],
                [30, 25, 20],
                12,
            ),
            (None, "nonmonotonic_or_duplicate"),
        )

    def test_insufficient_points(self):
        self.assertEqual(
            interpolate_match([5], [30], 5),
            (None, "insufficient_points"),
        )

    def test_invalid_rates(self):
        self.assertEqual(
            interpolate_match(
                [5, float("nan")],
                [30, 25],
                8,
            ),
            (None, "invalid_rates"),
        )

    def test_invalid_outcomes(self):
        self.assertEqual(
            interpolate_match(
                [5, 10],
                [30, float("nan")],
                8,
            ),
            (None, "invalid_outcomes"),
        )


if __name__ == "__main__":
    unittest.main()
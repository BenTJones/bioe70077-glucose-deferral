import unittest
import numpy as np
from scripts.collect_validation_scores import episode_weights, candidate_threshold

class TestValidationScores(unittest.TestCase):
    def test_equal_episode_mass(self):
        weights = episode_weights([2, 8])
        self.assertAlmostEqual(weights[:2].sum(), 0.5)
        self.assertAlmostEqual(weights[2:].sum(), 0.5)
        self.assertAlmostEqual(weights.sum(), 1.0)

    def test_weighted_threshold(self):
        threshold, rate = candidate_threshold([1, 2, 3, 4], [1, 1, 1, 1], 25)
        self.assertEqual(threshold, 3.0)
        self.assertAlmostEqual(rate, 25.0)

    def test_ties_do_not_defer(self):
        threshold, rate = candidate_threshold([1, 2, 2, 2], [1, 1, 1, 1], 25)
        self.assertEqual(threshold, 2.0)
        self.assertEqual(rate, 0.0)

    def test_weighting_changes_threshold(self):
        threshold, rate = candidate_threshold([1, 2, 3, 4], [0.5, 1/6, 1/6, 1/6], 50)
        self.assertEqual(threshold, 1.0)
        self.assertAlmostEqual(rate, 50.0)

    def test_invalid_inputs(self):
        for lengths in ([], [0], [-1], [1.5], [np.nan]):
            with self.assertRaises(ValueError):
                episode_weights(lengths)
        for scores, weights, target in (([np.nan], [1], 10), ([1], [0], 10), ([1, 2], [1], 10), ([1], [1], 100)):
            with self.assertRaises(ValueError):
                candidate_threshold(scores, weights, target)


if __name__ == '__main__':
    unittest.main()

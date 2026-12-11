import unittest
from src.envs.rewards import negative_risk_terminal

class TestNegativeRiskTerminal(unittest.TestCase):
    def reward(self, **overrides):
        params = {
            "risk": 20.0,
            "completed_steps": 120,
            "horizon_steps": 480,
            "terminated": False,
            "gamma": 0.99,
            "risk_scale": 100.0,
        }
        params.update(overrides)
        return negative_risk_terminal(**params)

    def test_zero_risk(self):
        self.assertEqual(self.reward(risk=0.0), 0.0)

    def test_scaled_risk(self):
        self.assertAlmostEqual(self.reward(), -0.2)

    def test_risk_cap(self):
        self.assertEqual(self.reward(risk=150.0), -1.0)

    def test_configurable_scale(self):
        self.assertAlmostEqual(
            self.reward(risk_scale=50.0), -0.4
        )

    def test_normal_horizon_completion(self):
        self.assertAlmostEqual(
            self.reward(completed_steps=480), -0.2
        )

    def test_terminal_at_horizon(self):
        self.assertEqual(
            self.reward(completed_steps=480, terminated=True),
            -1.0,
        )

    def test_terminal_penalty(self):
        expected = -sum(0.99 ** k for k in range(361))
        self.assertAlmostEqual(
            self.reward(terminated=True),
            expected,
        )

    def test_undiscounted_penalty(self):
        self.assertEqual(
            self.reward(terminated=True, gamma=1.0),
            -361.0,
        )

    def test_terminal_risk_independence(self):
        low = self.reward(risk=0.0, terminated=True)
        high = self.reward(risk=150.0, terminated=True)
        self.assertEqual(low, high)

    def test_earlier_termination_costs_more(self):
        early = self.reward(
            completed_steps=60, terminated=True
        )
        late = self.reward(
            completed_steps=400, terminated=True
        )
        self.assertLess(early, late)

    def test_discounted_absorbing_state_equivalence(self):
        for t in (1, 120, 240, 479, 480):
            terminal_reward = self.reward(
                completed_steps=t,
                terminated=True,
            )

            actual = (
                sum(-0.2 * 0.99 ** k for k in range(t - 1))
                + 0.99 ** (t - 1) * terminal_reward
            )

            expected = (
                sum(-0.2 * 0.99 ** k for k in range(t - 1))
                + sum(-0.99 ** k for k in range(t - 1, 480))
            )
            self.assertAlmostEqual(actual, expected)

    def test_invalid_risk(self):
        for value in (-1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.reward(risk=value)

    def test_invalid_scale(self):
        for value in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.reward(risk_scale=value)

    def test_invalid_gamma(self):
        for value in (0.0, -0.1, 1.01, float("nan")):
            with self.assertRaises(ValueError):
                self.reward(gamma=value)

    def test_invalid_completed_steps(self):
        for value in (0, -1, 481, 1.5, True):
            with self.assertRaises(ValueError):
                self.reward(completed_steps=value)

    def test_invalid_horizon(self):
        for value in (0, -1, 480.5, True):
            with self.assertRaises(ValueError):
                self.reward(horizon_steps=value)


if __name__ == "__main__":
    unittest.main()
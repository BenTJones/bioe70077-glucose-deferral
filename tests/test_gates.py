import unittest
from types import SimpleNamespace

import numpy as np

from src.gating.gates import (
    ConstantGate,
    DisagreementGate,
    RandomGate,
    ObservableRiskGate,
    observable_risk_score,
)

class TestGates(unittest.TestCase):
    def setUp(self):
        self.observation = np.array(
            [1.0, 0.0],
            dtype=np.float32,
        )

        self.prediction = SimpleNamespace(
            disagreement=0.25
        )

    def test_constant_gates(self):
        never = ConstantGate(False)
        always = ConstantGate(True)

        never.reset()
        always.reset()

        self.assertFalse(
            never.decide(
                self.observation,
                self.prediction,
            ).deferred
        )

        self.assertTrue(
            always.decide(
                self.observation,
                self.prediction,
            ).deferred
        )

    def test_disagreement_threshold(self):
        gate = DisagreementGate(0.20)

        decision = gate.decide(
            self.observation,
            self.prediction,
        )

        self.assertTrue(decision.deferred)
        self.assertEqual(decision.score, 0.25)

    def test_disagreement_below_threshold(self):
        gate = DisagreementGate(0.30)

        self.assertFalse(
            gate.decide(
                self.observation,
                self.prediction,
            ).deferred
        )

    def test_threshold_tie(self):
        gate = DisagreementGate(0.25)

        self.assertFalse(
            gate.decide(
                self.observation,
                self.prediction,
            ).deferred
        )

    def test_random_gate_extremes(self):
        never = RandomGate(0.0, seed=101)
        always = RandomGate(1.0, seed=101)

        never.reset()
        always.reset()

        for _ in range(100):
            self.assertFalse(
                never.decide(
                    self.observation,
                    self.prediction,
                ).deferred
            )

            self.assertTrue(
                always.decide(
                    self.observation,
                    self.prediction,
                ).deferred
            )

    def test_random_gate_reproducibility(self):
        gate = RandomGate(0.4, seed=101)

        def sequence():
            return [
                gate.decide(
                    self.observation,
                    self.prediction,
                )
                for _ in range(100)
            ]

        gate.reset()
        first = sequence()

        gate.reset()
        second = sequence()

        self.assertEqual(first, second)

    def test_random_gate_decision_rule(self):
        gate = RandomGate(0.4, seed=101)

        gate.reset()

        expected_rng = np.random.default_rng(
            101
        )

        for _ in range(100):
            expected_draw = float(
                expected_rng.random()
            )

            decision = gate.decide(
                self.observation,
                self.prediction,
            )

            self.assertEqual(
                decision.score,
                expected_draw,
            )

            self.assertEqual(
                decision.deferred,
                expected_draw < 0.4,
            )

    def test_random_gate_global_rng_independence(self):
        gate = RandomGate(0.4, seed=101)

        before = np.random.get_state()

        gate.reset()

        for _ in range(100):
            gate.decide(
                self.observation,
                self.prediction,
            )

        after = np.random.get_state()

        self.assertEqual(before[0], after[0])

        np.testing.assert_array_equal(
            before[1],
            after[1],
        )

        self.assertEqual(before[2:], after[2:])

    def test_observable_risk_ranking(self):
        low = np.array([0.5, 0.0])
        high = np.array([1.5, 0.0])

        self.assertEqual(
            observable_risk_score(low),
            -50.0,
        )

        self.assertEqual(
            observable_risk_score(high),
            -150.0,
        )

        self.assertGreater(
            observable_risk_score(low),
            observable_risk_score(high),
        )

    def test_observable_risk_decision(self):
        gate = ObservableRiskGate(-100.0)

        low = np.array([0.5])
        high = np.array([1.5])

        self.assertTrue(
            gate.decide(
                low,
                self.prediction,
            ).deferred
        )

        self.assertFalse(
            gate.decide(
                high,
                self.prediction,
            ).deferred
        )

        self.assertFalse(
            gate.decide(
                self.observation,
                self.prediction,
            ).deferred
        )

    def test_invalid_parameters(self):
        for threshold in [-1, np.nan, np.inf]:
            with self.subTest(threshold=threshold):
                with self.assertRaises(ValueError):
                    DisagreementGate(threshold)

        for probability in [
            -0.1, 1.1, np.nan, np.inf
        ]:
            with self.subTest(probability=probability):
                with self.assertRaises(ValueError):
                    RandomGate(
                        probability,
                        seed=101,
                    )

        for threshold in [np.nan, np.inf]:
            with self.assertRaises(ValueError):
                ObservableRiskGate(threshold)

    def test_random_requires_reset(self):
        gate = RandomGate(0.5, seed=101)

        with self.assertRaises(RuntimeError):
            gate.decide(
                self.observation,
                self.prediction,
            )

    def test_invalid_observable_cgm(self):
        for value in [-1.0, 11.0, np.nan, np.inf]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    observable_risk_score(
                        np.array([value])
                    )


if __name__ == "__main__":
    unittest.main()
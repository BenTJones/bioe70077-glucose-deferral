import unittest
import pandas as pd
from scripts.eval_recovery_action_space import factorial_effects

class TestFactorialAnalysis(unittest.TestCase):

    def fixture(self):

        return pd.DataFrame([
            {
                "condition": condition,
                "training_seed": 7201,
                "mean_tir_pct": 100 - tbr,
                "mean_tbr70_pct": tbr,
                "mean_tbr54_pct": 0.0,
                "terminations": 0,
                "mean_completion_pct": 100.0,
            }
            for condition, tbr in (
                ("F0", 30.0),
                ("F1", 25.0),
                ("F2", 20.0),
                ("F3", 8.0),
            )
        ])

    def test_factorial_contrasts(self):

        results = factorial_effects(self.fixture())

        row = results[
            results["metric"] == "mean_tbr70_pct"
        ].iloc[0]

        self.assertEqual(row["F1_minus_F0"], -5.0)
        self.assertEqual(row["F2_minus_F0"], -10.0)
        self.assertEqual(row["F3_minus_F2"], -12.0)
        self.assertEqual(row["F3_minus_F1"], -17.0)
        self.assertEqual(row["F3_minus_F0"], -22.0)
        self.assertEqual(row["interaction"], -7.0)

    def test_missing_condition_rejected(self):

        frame = self.fixture().iloc[:3]

        with self.assertRaises(RuntimeError):
            factorial_effects(frame)


if __name__ == "__main__":
    unittest.main()
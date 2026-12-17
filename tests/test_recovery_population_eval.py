import unittest
import pandas as pd
from scripts.train_glucose import root, load_json
from scripts.eval_recovery_population import (
    assess_policy,
    validate_episode_grid,
)

class TestPopulationEvaluation(unittest.TestCase):

    def setUp(self):
        self.spec = load_json(
            root / "configs/exp_7d_population.json"
        )

        self.patients = ["adult#004", "adult#005"]

        records = []

        for patient in self.patients:
            for seed in self.spec["validation"]["episode_seeds"]:
                for controller in self.spec["validation"]["controllers"]:

                    records.append({
                        "patient_name": patient,
                        "episode_seed": seed,
                        "controller": controller,
                        "tir_pct": (
                            80.0 if controller == "ppo" else 50.0
                        ),
                        "tbr_70_pct": 5.0,
                        "tbr_54_pct": 1.0,
                        "terminated": False,
                        "completion_pct": 100.0,
                    })

        self.frame = pd.DataFrame(records)

    def assess(self):
        return assess_policy(
            self.frame,
            self.spec["competence"],
        )

    def test_complete_grid(self):
        validate_episode_grid(
            self.frame,
            self.patients,
            self.spec["validation"],
        )

    def test_duplicate_grid_rejected(self):
        duplicate = pd.concat(
            [self.frame, self.frame.iloc[[0]]],
            ignore_index=True,
        )

        with self.assertRaises(RuntimeError):
            validate_episode_grid(
                duplicate,
                self.patients,
                self.spec["validation"],
            )

    def test_competence_pass(self):
        self.assertTrue(self.assess()["passed"])

    def test_hypoglycaemia_failure(self):
        mask = (
            (self.frame["controller"] == "ppo")
            & (self.frame["patient_name"] == "adult#004")
        )

        self.frame.loc[mask, "tbr_70_pct"] = 25.0
        self.frame.loc[mask, "tir_pct"] = 75.0

        result = self.assess()

        self.assertFalse(result["pass_patient_tbr"])
        self.assertFalse(result["passed"])

    def test_termination_failure(self):
        index = self.frame.index[
            self.frame["controller"] == "ppo"
        ][0]

        self.frame.loc[index, "terminated"] = True
        self.frame.loc[index, "completion_pct"] = 50.0

        self.assertFalse(self.assess()["passed"])

    def test_no_learning_improvement(self):
        self.frame.loc[
            self.frame["controller"] == "initial_ppo",
            "tir_pct",
        ] = 85.0

        self.assertFalse(
            self.assess()["pass_improvement"]
        )


if __name__ == "__main__":
    unittest.main()
import copy
import tempfile
import unittest
from pathlib import Path
import pandas as pd
from scripts.train_glucose import root, load_json, save_json
from scripts.prep_recovery_feasibility import (
    candidate_configs,
)
from scripts.eval_recovery_feasibility import (
    observed_glucose_metrics,
    competence_assessment,
    find_completed_run,
)

class TestRecoveryFeasibility(unittest.TestCase):

    def setUp(self):
        self.spec = load_json(
            root / "configs/exp_7b_feasibility.json"
        )

    def test_matched_candidate_configurations(self):
        candidates = candidate_configs(self.spec)

        first = copy.deepcopy(candidates["R0"])
        second = copy.deepcopy(candidates["R1"])

        self.assertEqual(
            first["training"]["policy"]["architecture"],
            "mlp",
        )

        self.assertEqual(
            second["training"]["policy"]["architecture"],
            "lstm_history",
        )

        for config in (first, second):
            config.pop("run_name")
            config.pop("output_directory")
            config["training"]["policy"].pop(
                "architecture"
            )

        second["training"]["policy"].pop("lstm")

        self.assertEqual(first, second)

    def test_complete_rollout_budget(self):
        for config in candidate_configs(
            self.spec
        ).values():
            training = config["training"]

            self.assertEqual(
                training["total_timesteps"],
                251904,
            )

            self.assertEqual(
                training["total_timesteps"]
                % training["ppo"]["n_steps"],
                0,
            )

    def test_time_weighted_glucose_metrics(self):
        rows = [
            {"bg": 69, "sample_time": 1},
            {"bg": 70, "sample_time": 2},
            {"bg": 180, "sample_time": 3},
            {"bg": 181, "sample_time": 4},
        ]

        tir, tbr = observed_glucose_metrics(rows)

        self.assertAlmostEqual(tir, 50.0)
        self.assertAlmostEqual(tbr, 10.0)

    def competence_fixture(self):
        records = []

        for seed in self.spec[
            "validation"
        ]["episode_seeds"]:

            for name, tir in (
                ("R1_final", 75.0),
                ("R1_initial", 30.0),
                ("random", 40.0),
            ):
                records.append({
                    "patient_name":
                        self.spec["training_patient"],
                    "episode_seed": seed,
                    "controller": name,
                    "observed_tir_pct": tir,
                    "observed_tbr70_pct": 5.0,
                    "terminated": False,
                    "completion_pct": 100.0,
                })

        return pd.DataFrame(records)

    def test_competence_pass(self):
        episodes = self.competence_fixture()

        result = competence_assessment(
            episodes, "R1", self.spec
        )

        self.assertTrue(result["passed"])

    def test_termination_prevents_pass(self):
        episodes = self.competence_fixture()

        index = episodes.index[
            episodes["controller"] == "R1_final"
        ][0]

        episodes.loc[index, "terminated"] = True
        episodes.loc[index, "completion_pct"] = 50.0

        result = competence_assessment(
            episodes, "R1", self.spec
        )

        self.assertFalse(result["passed"])

    def test_ambiguous_checkpoint_selection_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)

            for name in ("run_a", "run_b"):
                run = directory / name
                run.mkdir()

                save_json(
                    run / "status.json",
                    {"status": "completed"},
                )

            with self.assertRaises(RuntimeError):
                find_completed_run({
                    "output_directory": str(directory),
                })


if __name__ == "__main__":
    unittest.main()
import copy
import unittest

from scripts.train_glucose import root, load_json

from scripts.prep_recovery_population import (
    build_population_configs,
    comparable_config,
)


class TestRecoveryPopulation(unittest.TestCase):

    def setUp(self):
        self.spec = load_json(
            root / "configs/exp_7d_population.json"
        )

        self.candidates = build_population_configs(
            self.spec
        )

    def test_candidate_count(self):
        self.assertEqual(
            len(self.candidates),
            10,
        )

    def test_matched_seeds(self):
        for seed in self.spec["training_seeds"]:
            mlp = self.candidates[f"MLP_{seed}"]
            lstm = self.candidates[f"LSTM_{seed}"]

            self.assertEqual(
                mlp["training"]["seed"],
                seed,
            )

            self.assertEqual(
                lstm["training"]["seed"],
                seed,
            )

            self.assertEqual(
                comparable_config(mlp),
                comparable_config(lstm),
            )

    def test_training_restriction_removed(self):
        for config in self.candidates.values():
            self.assertNotIn(
                "training_patient",
                config["environment_overrides"],
            )

    def test_matched_budget(self):
        for config in self.candidates.values():
            self.assertEqual(
                config["training"]["total_timesteps"],
                251904,
            )

    def test_duplicate_seed_rejected(self):
        spec = copy.deepcopy(self.spec)

        spec["training_seeds"] = [7201, 7201]

        with self.assertRaises(ValueError):
            build_population_configs(spec)

    def test_invalid_budget_rejected(self):
        spec = copy.deepcopy(self.spec)

        spec["total_timesteps"] = 250000

        with self.assertRaises(ValueError):
            build_population_configs(spec)


if __name__ == "__main__":
    unittest.main()
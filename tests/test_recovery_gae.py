import copy
import unittest
from scripts.train_glucose import root, load_json
from scripts.prep_recovery_gae import build_configs

class TestRecoveryGAE(unittest.TestCase):

    def setUp(self):

        self.spec = load_json(
            root / "configs/exp_7e_gae.json"
        )

        self.source = load_json(
            root / self.spec["source_spec"]
        )

    def test_candidate_count(self):

        self.assertEqual(
            len(build_configs(self.spec)),
            3,
        )

    def test_only_lambda_changes_learning(self):

        for name, config in build_configs(
            self.spec
        ).items():

            base = load_json(
                root / self.source["config_directory"]
                / f"{name}.json"
            )

            self.assertEqual(
                config["training"]["ppo"]["gae_lambda"],
                0.97,
            )

            expected = copy.deepcopy(base)

            expected["experiment_id"] = "EXP-7E"

            expected["output_directory"] = (
                f"results/raw/EXP-7E/{name}"
            )

            expected["training"]["ppo"]["gae_lambda"] = 0.97

            self.assertEqual(config, expected)

    def test_unplanned_seeds_rejected(self):

        spec = copy.deepcopy(self.spec)

        spec["training_seeds"] = [7203, 7204, 7205]

        with self.assertRaises(ValueError):
            build_configs(spec)

    def test_unplanned_lambda_rejected(self):

        spec = copy.deepcopy(self.spec)

        spec["gae_lambda"] = 0.99

        with self.assertRaises(ValueError):
            build_configs(spec)


if __name__ == "__main__":
    unittest.main()
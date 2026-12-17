import copy
import unittest
from scripts.train_glucose import root, load_json
from scripts.prep_recovery_action_space import build_configs

class TestRecoveryActionSpace(unittest.TestCase):

    def setUp(self):
        self.spec = load_json(
            root / "configs/exp_7f_action_space.json"
        )

        self.source = load_json(
            root / self.spec["source_spec"]
        )

    def test_candidate_count(self):
        self.assertEqual(
            len(build_configs(self.spec)), 9
        )

    def test_only_planned_changes(self):

        for name, candidate in build_configs(self.spec).items():

            seed = candidate["training"]["seed"]

            base = load_json(
                root / self.source["config_directory"]
                / f"LSTM_{seed}.json"
            )

            restored = copy.deepcopy(candidate)

            for key in (
                "experiment_id", "run_name", "output_directory"
            ):
                restored[key] = base[key]

            restored["environment_overrides"] = copy.deepcopy(
                base["environment_overrides"]
            )

            for key in ("initial_action_rate", "log_std_init"):
                restored["training"]["policy"][key] = (
                    base["training"]["policy"][key]
                )

            self.assertEqual(restored, base)

            variant = name.split("_")[0]
            settings = self.spec["variants"][variant]

            expected_overrides = copy.deepcopy(
                base["environment_overrides"]
            )

            expected_overrides.update({
                "learned_action_max": settings["maximum"],
                "learned_action_curvature": settings["curvature"],
            })

            self.assertEqual(
                candidate["environment_overrides"],
                expected_overrides,
            )

            self.assertEqual(
                candidate["training"]["policy"][
                    "initial_action_rate"
                ],
                0.05,
            )

    def test_unplanned_ceiling_rejected(self):
        spec = copy.deepcopy(self.spec)
        spec["variants"]["F3"]["maximum"] = 1.0

        with self.assertRaises(ValueError):
            build_configs(spec)

    def test_unplanned_seeds_rejected(self):
        spec = copy.deepcopy(self.spec)
        spec["training_seeds"] = [7203, 7204, 7205]

        with self.assertRaises(ValueError):
            build_configs(spec)


if __name__ == "__main__":
    unittest.main()
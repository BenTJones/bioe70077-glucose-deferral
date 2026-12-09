import json
import unittest
from pathlib import Path
import numpy as np
from src.envs.scenario_seeds import (
    load_scenario_manifest,
    get_seed_range,
    validate_episode_seed,
    sample_episode_seed,
    derive_component_seeds
)
from src.envs.simglucose_env import GlucoseControlEnv
root = Path(__file__).resolve().parents[1]

class TestScenarioSeeds(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.manifest = load_scenario_manifest(
            "manifests/scenario_splits.json"
        )

        cls.partitions = (
            "train",
            "validation",
            "test"
        )

    def test_disjoint_episode_seed_banks(self):
        banks = [
            set(get_seed_range(self.manifest, partition))
            for partition in self.partitions
        ]

        self.assertTrue(banks[0].isdisjoint(banks[1]))
        self.assertTrue(banks[0].isdisjoint(banks[2]))
        self.assertTrue(banks[1].isdisjoint(banks[2]))

    def test_bank_sizes(self):
        expected = {
            "train": 10000,
            "validation": 100,
            "test": 100
        }

        for partition, size in expected.items():
            self.assertEqual(
                len(get_seed_range(
                    self.manifest, partition
                )),
                size
            )

    def test_diagnostic_seed_exclusion(self):
        excluded = self.manifest[
            "excluded_diagnostic_seeds"
        ]

        for partition in self.partitions:
            bank = get_seed_range(
                self.manifest, partition
            )

            for seed in excluded:
                self.assertNotIn(seed, bank)

    def test_component_seed_uniqueness(self):
        observed = {
            "patient": set(),
            "sensor": set(),
            "scenario": set()
        }

        for partition in self.partitions:
            bank = get_seed_range(
                self.manifest, partition
            )

            for episode_seed in bank:
                components = derive_component_seeds(
                    episode_seed
                )

                for name, seed in components.items():
                    self.assertNotIn(
                        seed,
                        observed[name],
                        msg=(
                            f"Component collision: {name}, "
                            f"episode seed {episode_seed}"
                        )
                    )

                    observed[name].add(seed)

    def test_reproducible_sampling(self):
        rng_a = np.random.default_rng(42)
        rng_b = np.random.default_rng(42)

        seeds_a = [
            sample_episode_seed(
                self.manifest, "train", rng_a
            )
            for _ in range(100)
        ]

        seeds_b = [
            sample_episode_seed(
                self.manifest, "train", rng_b
            )
            for _ in range(100)
        ]

        self.assertEqual(seeds_a, seeds_b)

        for seed in seeds_a:
            validate_episode_seed(
                self.manifest, "train", seed
            )

    def test_environment_seed_enforcement(self):
        config = json.loads(
            (
                root / "configs/glucose_env_dev.json"
            ).read_text(encoding="utf-8")
        )

        env = GlucoseControlEnv(config)

        try:
            for forbidden_seed in [42, 200000, 300000]:
                with self.subTest(seed=forbidden_seed):
                    with self.assertRaises(ValueError):
                        env.reset(
                            options={
                                "patient_name": "adult#001",
                                "episode_seed": forbidden_seed
                            }
                        )
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()

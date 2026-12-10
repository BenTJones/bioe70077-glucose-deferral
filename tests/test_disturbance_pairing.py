import json
import unittest
from pathlib import Path
import numpy as np
from src.envs.simglucose_env import GlucoseControlEnv
from simglucose.controller.base import Action

root = Path(__file__).resolve().parents[1]

class TestDisturbancePairing(unittest.TestCase):

    def setUp(self):
        self.config = json.loads(
            (
                root / "configs/glucose_env_dev.json"
            ).read_text(encoding="utf-8")
        )

        self.env_a = GlucoseControlEnv(self.config)
        self.env_b = GlucoseControlEnv(self.config)

    def tearDown(self):
        self.env_a.close()
        self.env_b.close()

    def test_paired_meal_disturbances(self):
        options = {"patient_name": "adult#001",
            "episode_seed": 100000}

        obs_a, info_a = self.env_a.reset(seed=42, options=options)

        obs_b, info_b = self.env_b.reset(seed=42, options=options)

        np.testing.assert_array_equal(obs_a, obs_b)
        self.assertEqual(info_a["bg"], info_b["bg"])
        self.assertEqual(
            info_a["component_seeds"],
            info_b["component_seeds"]
        )

        action_a = Action(
            basal=float(np.float32(0.0)),
            bolus=0.0
        )

        action_b = Action(
            basal=float(np.float32(0.01)),
            bolus=0.0
        )

        meals_a = []
        meals_b = []
        glucose_a = []
        glucose_b = []

        for _ in range(480):
            _, _, term_a, trunc_a, info_a = self.env_a.step_native(action_a)

            _, _, term_b, trunc_b, info_b = self.env_b.step_native(action_b)

            self.assertEqual(
                info_a["time"], info_b["time"]
            )

            meals_a.append(info_a["meal"])
            meals_b.append(info_b["meal"])

            glucose_a.append(info_a["bg"])
            glucose_b.append(info_b["bg"])

            if term_a or trunc_a or term_b or trunc_b:
                break
            
        expected_decisions = int(
            self.env_a.horizon_minutes
            / self.env_a.sample_time
        )

        self.assertEqual(
            len(meals_a),
            expected_decisions
        )

        self.assertEqual(
            len(meals_b),
            expected_decisions
        )

        self.assertFalse(term_a)
        self.assertFalse(term_b)

        self.assertTrue(trunc_a)
        self.assertTrue(trunc_b)

        np.testing.assert_array_equal(
            meals_a, meals_b
        )

        self.assertGreater(
            sum(meals_a), 0.0,
            msg="No nonzero meals observed during pairing test"
        )

        self.assertFalse(
            np.array_equal(glucose_a, glucose_b),
            msg="Actions did not produce divergent trajectories"
        )

        print(
            f"\nPaired decisions: {len(meals_a)}"
        )

        print(
            f"Nonzero meal intervals: "
            f"{np.count_nonzero(meals_a)}"
        )

        print(
            f"Matched simulated minutes: "
            f"{len(meals_a) * self.env_a.sample_time}"
        )


if __name__ == "__main__":
    unittest.main()

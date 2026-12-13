import json
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.agents.ensemble import (
    PolicyEnsemble,
    EnsembleController,
)
from src.agents.gated_controller import (
    GatedController,
)
from src.envs.simglucose_env import (
    GlucoseControlEnv,
)
from src.eval.rollout import (
    NativeReferenceController,
    run_episode,
)
from src.gating.gates import (
    ConstantGate,
    RandomGate,
)


ROOT = Path(__file__).resolve().parents[1]
PHYSICAL_FIELDS = [
    "patient_name",
    "episode_seed",
    "decision",
    "elapsed_minutes",
    "sample_time",
    "pre_action_cgm",
    "bg",
    "cgm",
    "meal",
    "requested_basal",
    "requested_bolus",
    "applied_basal",
    "applied_bolus",
    "applied_insulin_rate",
    "reward",
    "terminated",
    "truncated",
]

DEFERRAL_FIELDS = {
    "deferral_count",
    "deferral_rate_pct",
    "deferral_minutes",
    "action_changed_count",
    "action_changed_rate_pct",
    "changed_given_deferral_pct",
}


class FixedPolicy:
    def __init__(self, env, action):
        self.observation_space = (
            env.observation_space
        )

        self.action_space = (
            env.action_space
        )

        self.action = np.array(
            [action],
            dtype=np.float32,
        )

    def predict(
        self,
        observation,
        deterministic=True,
    ):
        return self.action.copy(), None


class TestGatingIntegration(unittest.TestCase):
    def setUp(self):
        config = json.loads(
            (ROOT / "configs/glucose_env_dev.json")
            .read_text(encoding="utf-8")
        )

        config.update({
            "partition": "train",
            "horizon_minutes": 30,
            "learned_action_min": 0.0,
            "learned_action_max": 0.1,
            "history_steps": 20,
            "insulin_history_scale": 1.0,
            "include_clock": False,
            "reward": "negative_risk_terminal",
            "reward_gamma": 0.99,
            "reward_risk_scale": 100.0,
        })

        self.env = GlucoseControlEnv(config)

        self.ensemble = PolicyEnsemble([
            FixedPolicy(self.env, -0.5),
            FixedPolicy(self.env, 0.5),
        ])

    def tearDown(self):
        self.env.close()

    def rollout(self, controller):
        metrics, rows = run_episode(
            env=self.env,
            controller=controller,
            patient_name="adult#001",
            episode_seed=100000,
            gymnasium_seed=42,
        )

        self.assertEqual(
            len(rows),
            10,
        )

        return metrics, rows

    def assert_physical_equivalence(
        self,
        first_metrics,
        first_rows,
        second_metrics,
        second_rows,
    ):
        self.assertEqual(
            len(first_rows),
            len(second_rows),
        )

        for first, second in zip(
            first_rows,
            second_rows,
        ):
            for field in PHYSICAL_FIELDS:
                self.assertEqual(
                    first[field],
                    second[field],
                    msg=f"Mismatch in {field}",
                )

        first = {
            key: value
            for key, value in first_metrics.items()
            if key not in DEFERRAL_FIELDS
        }

        second = {
            key: value
            for key, value in second_metrics.items()
            if key not in DEFERRAL_FIELDS
        }

        self.assertEqual(first, second)

    def test_never_defer_matches_ungated(self):
        baseline = EnsembleController(
            self.ensemble
        )

        gated = GatedController(
            self.ensemble,
            ConstantGate(False),
        )

        baseline_metrics, baseline_rows = (
            self.rollout(baseline)
        )

        gated_metrics, gated_rows = (
            self.rollout(gated)
        )

        self.assert_physical_equivalence(
            baseline_metrics,
            baseline_rows,
            gated_metrics,
            gated_rows,
        )

        self.assertEqual(
            gated_metrics["deferral_count"],
            0,
        )

        self.assertEqual(
            gated_metrics["action_changed_count"],
            0,
        )

        self.assertEqual(
            baseline_metrics["deferral_rate_pct"],
            0.0,
        )

        self.assertTrue(
            all(
                row["deferred"] is False
                for row in gated_rows
            )
        )

    def test_always_defer_matches_reference(self):
        reference = NativeReferenceController()

        gated = GatedController(
            self.ensemble,
            ConstantGate(True),
        )

        reference_metrics, reference_rows = (
            self.rollout(reference)
        )

        gated_metrics, gated_rows = (
            self.rollout(gated)
        )

        self.assert_physical_equivalence(
            reference_metrics,
            reference_rows,
            gated_metrics,
            gated_rows,
        )

        self.assertEqual(
            gated_metrics["deferral_count"],
            10,
        )

        self.assertEqual(
            gated_metrics["deferral_rate_pct"],
            100.0,
        )

        self.assertEqual(
            gated_metrics["deferral_minutes"],
            30.0,
        )

        self.assertIsNone(
            reference_metrics["deferral_count"]
        )

    def test_random_deferral_accounting(self):
        seed = 9101
        probability = 0.4

        gated = GatedController(
            self.ensemble,
            RandomGate(
                probability,
                seed=seed,
            ),
        )

        metrics, rows = self.rollout(gated)

        expected_rng = np.random.default_rng(
            seed
        )

        expected = [
            bool(expected_rng.random() < probability)
            for _ in rows
        ]

        actual = [
            row["deferred"]
            for row in rows
        ]

        self.assertEqual(actual, expected)

        expected_count = sum(expected)

        self.assertEqual(
            metrics["deferral_count"],
            expected_count,
        )

        self.assertAlmostEqual(
            metrics["deferral_rate_pct"],
            100.0 * expected_count / len(rows),
        )

        self.assertAlmostEqual(
            metrics["deferral_minutes"],
            expected_count * self.env.sample_time,
        )

        changed_count = sum(
            row["action_changed"]
            for row in rows
        )

        self.assertEqual(
            metrics["action_changed_count"],
            changed_count,
        )

        self.assertAlmostEqual(
            metrics["action_changed_rate_pct"],
            100.0 * changed_count / len(rows),
        )

        self.assertLessEqual(
            changed_count,
            expected_count,
        )

        if expected_count:
            self.assertAlmostEqual(
                metrics["changed_given_deferral_pct"],
                100.0 * changed_count / expected_count,
            )
        else:
            self.assertIsNone(
                metrics["changed_given_deferral_pct"]
            )

        for row in rows:
            if row["action_changed"]:
                self.assertTrue(row["deferred"])

    def test_deferral_without_action_change(self):
        gated = GatedController(
            self.ensemble,
            ConstantGate(True),
        )

        identical_action = (
            self.env.action_mapping.to_native(
                np.array(
                    [0.0],
                    dtype=np.float32,
                )
            )
        )

        with patch.object(
            gated.reference,
            "predict_from_step",
            return_value=identical_action,
        ):
            metrics, rows = self.rollout(gated)

        self.assertEqual(
            metrics["deferral_count"],
            10,
        )

        self.assertEqual(
            metrics["deferral_rate_pct"],
            100.0,
        )

        self.assertEqual(
            metrics["action_changed_count"],
            0,
        )

        self.assertEqual(
            metrics["changed_given_deferral_pct"],
            0.0,
        )

        self.assertTrue(
            all(
                row["action_changed"] is False
                for row in rows
            )
        )

    def test_random_gate_episode_reset(self):
        controller = GatedController(
            self.ensemble,
            RandomGate(0.4, seed=9101),
        )

        first_metrics, first_rows = (
            self.rollout(controller)
        )

        second_metrics, second_rows = (
            self.rollout(controller)
        )

        self.assertEqual(
            first_rows,
            second_rows,
        )

        self.assertEqual(
            first_metrics,
            second_metrics,
        )


if __name__ == "__main__":
    unittest.main()
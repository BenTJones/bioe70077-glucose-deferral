import math
import unittest
import numpy as np
import pandas as pd
from simglucose.actuator.pump import InsulinPump
from src.envs.action_mapping import ActionMapping
from scripts.preflight_recovery_action_space import (
    gaussian_nodes,
    distribution_statistics,
    assess_preflight,
)

class TestActionSpacePreflight(unittest.TestCase):

    def test_gaussian_nodes(self):

        nodes = gaussian_nodes(1024)

        self.assertEqual(len(nodes), 1024)
        self.assertTrue(np.isfinite(nodes).all())

        np.testing.assert_allclose(
            nodes,
            -nodes[::-1],
            atol=1e-12,
        )

    def test_affine_distribution(self):

        mapping = ActionMapping(0.0, 0.1)

        result = distribution_statistics(
            mean=0.0,
            std=math.exp(-1),
            mapping=mapping,
            pump=InsulinPump.withName("Insulet"),
            nodes=gaussian_nodes(1024),
        )

        self.assertAlmostEqual(
            result["applied_mean"], 0.05, places=5
        )

        self.assertAlmostEqual(
            result["applied_q50"], 0.05, places=5
        )

        self.assertAlmostEqual(
            result["boundary_probability"],
            0.00656219167259,
            places=8,
        )

    def fixture(self):

        baseline = {
            "condition": "F0",
            "training_seed": 7201,
            "patient_name": "synthetic",
            "episode_seed": 1,
            "observation_step": 0,
            "observation_sha256": "identical",
            "policy_parameters": 100,
            "applied_q50": 0.05,
            "applied_sd": 0.018,
            "boundary_probability": 0.006,
        }

        candidate = dict(
            baseline,
            condition="F3",
        )

        settings = {
            "maximum_median_difference": 0.0025,
            "minimum_sd_ratio": 0.75,
            "maximum_sd_ratio": 1.25,
            "maximum_boundary_probability": 0.05,
        }

        return pd.DataFrame([
            baseline,
            candidate,
        ]), settings

    def test_matched_preflight_passes(self):

        frame, settings = self.fixture()

        _, decision = assess_preflight(
            frame, settings
        )

        self.assertTrue(decision["passed"])

    def test_unmatched_observation_rejected(self):

        frame, settings = self.fixture()

        frame.loc[1, "observation_sha256"] = (
            "different"
        )

        with self.assertRaises(RuntimeError):
            assess_preflight(frame, settings)

    def test_mismatched_median_fails(self):

        frame, settings = self.fixture()

        frame.loc[1, "applied_q50"] = 0.15

        _, decision = assess_preflight(
            frame, settings
        )

        self.assertFalse(decision["passed"])
        self.assertFalse(
            decision["checks"]["matched_medians"]
        )


if __name__ == "__main__":
    unittest.main()
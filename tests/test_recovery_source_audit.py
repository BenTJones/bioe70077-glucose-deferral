import unittest
import tempfile
from pathlib import Path

import pandas as pd

from scripts.train_glucose import sha256

from scripts.audit_recovery_sources import (
    verify_output_hashes,
    validate_metrics,
    validate_validation_grid,
)


class TestOutputHashes(unittest.TestCase):

    def test_valid_hash(self):

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "result.csv"

            path.write_text("value\n1\n")

            provenance = {
                "output_sha256": {
                    "result.csv": sha256(path),
                },
            }

            result = verify_output_hashes(
                Path(directory),
                provenance,
            )

            self.assertEqual(result["status"], "passed")
            self.assertEqual(result["verified_files"], 1)

    def test_modified_file(self):

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "result.csv"

            path.write_text("value\n1\n")

            provenance = {
                "output_sha256": {
                    "result.csv": sha256(path),
                },
            }

            path.write_text("value\n2\n")

            with self.assertRaises(RuntimeError):

                verify_output_hashes(
                    Path(directory),
                    provenance,
                )

    def test_missing_hash_register(self):

        result = verify_output_hashes(
            Path("."),
            {},
        )

        self.assertEqual(
            result["status"],
            "no_recorded_output_hashes",
        )


class TestMetricValidation(unittest.TestCase):

    def make_frame(self):

        return pd.DataFrame({
            "tir_pct": [70.0],
            "tbr_70_pct": [10.0],
            "tbr_54_pct": [5.0],
            "tar_180_pct": [20.0],
            "tar_250_pct": [8.0],
            "completed_steps": [480],
            "expected_steps": [480],
            "completion_pct": [100.0],
            "terminated": [False],
        })

    def test_valid_metrics(self):

        validate_metrics(
            self.make_frame(),
            480,
        )

    def test_invalid_partition(self):

        frame = self.make_frame()

        frame.loc[0, "tir_pct"] = 80.0

        with self.assertRaises(AssertionError):

            validate_metrics(frame, 480)

    def test_invalid_severe_hypoglycaemia(self):

        frame = self.make_frame()

        frame.loc[0, "tbr_54_pct"] = 15.0

        with self.assertRaises(RuntimeError):

            validate_metrics(frame, 480)

    def test_partial_completion(self):

        frame = self.make_frame()

        frame.loc[0, "completed_steps"] = 240
        frame.loc[0, "completion_pct"] = 50.0
        frame.loc[0, "terminated"] = True

        validate_metrics(frame, 480)

    def test_incorrect_completion(self):

        frame = self.make_frame()

        frame.loc[0, "completed_steps"] = 240

        with self.assertRaises(AssertionError):

            validate_metrics(frame, 480)

    def test_invalid_episode_length(self):

        frame = self.make_frame()

        frame.loc[0, "completed_steps"] = 481

        with self.assertRaises(RuntimeError):

            validate_metrics(frame, 480)


class TestValidationGrid(unittest.TestCase):

    def setUp(self):

        self.spec = {
            "validation_patients": [
                "adult#004",
                "adult#005",
            ],
            "validation_episode_seeds": [200000, 200001],
        }

        self.frame = pd.DataFrame({
            "condition": ["F1"] * 4,
            "training_seed": [7201] * 4,
            "controller": ["ppo"] * 4,
            "patient_name": [
                "adult#004",
                "adult#004",
                "adult#005",
                "adult#005",
            ],
            "episode_seed": [
                200000,
                200001,
                200000,
                200001,
            ],
        })

        self.groups = [
            "condition",
            "training_seed",
            "controller",
        ]

    def test_valid_grid(self):

        validate_validation_grid(
            self.frame,
            self.spec,
            self.groups,
        )

    def test_missing_episode(self):

        with self.assertRaises(RuntimeError):

            validate_validation_grid(
                self.frame.iloc[:3],
                self.spec,
                self.groups,
            )

    def test_duplicate_episode(self):

        frame = pd.concat(
            [self.frame, self.frame.iloc[:1]],
            ignore_index=True,
        )

        with self.assertRaises(RuntimeError):

            validate_validation_grid(
                frame,
                self.spec,
                self.groups,
            )

    def test_test_patient_leakage(self):

        frame = self.frame.copy()

        frame.loc[0, "patient_name"] = "adult#003"

        with self.assertRaises(RuntimeError):

            validate_validation_grid(
                frame,
                self.spec,
                self.groups,
            )

    def test_test_scenario_leakage(self):

        frame = self.frame.copy()

        frame.loc[0, "episode_seed"] = 300000

        with self.assertRaises(RuntimeError):

            validate_validation_grid(
                frame,
                self.spec,
                self.groups,
            )


if __name__ == "__main__":
    unittest.main()
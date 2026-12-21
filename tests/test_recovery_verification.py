import hashlib
import io
import tempfile
import unittest

from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.verify_recovery_mechanisms import (
    sha256,
    verify_hash,
    verify_output_register,
)

from scripts.verify_recovery_statistics import (
    close,
    verify_unique,
    verify_episode_metrics,
    verify_policy_metrics,
    verify_competence,
    verify_policy_set,
)


def make_episodes():

    rows = []

    for patient, steps, low, normal, high in [
        ("adult#004", 480, 48, 384, 48),
        ("adult#005", 120, 96, 24, 0),
    ]:

        row = {
            "policy_id": "policy_1",
            "patient_name": patient,
            "episode_seed": 200000,
            "completed_steps": steps,
            "expected_steps": 480,
            "elapsed_minutes": 3 * steps,
            "missing_minutes": 3 * (480 - steps),
            "completion_pct": 100 * steps / 480,
            "terminated": steps < 480,
            "mean_insulin_rate": 0.04,
        }

        counts = {
            "tir": normal,
            "tbr_70": low,
            "tbr_54": 0,
            "tar_180": high,
            "tar_250": 0,
        }

        for metric, count in counts.items():

            row[f"{metric}_count"] = count

            row[f"{metric}_pct"] = (
                100 * count / steps
            )

            row[f"{metric}_lower_pct"] = (
                100 * count / 480
            )

            row[f"{metric}_upper_pct"] = (
                100 * (count + 480 - steps) / 480
            )

        rows.append(row)

    return pd.DataFrame(rows)


def make_policy():

    return pd.DataFrame(
        [
            {
                "policy_id": "policy_1",
                "episodes": 2,
                "decisions": 600,
                "terminations": 1,
                "tir_pct": 50.0,
                "tbr_70_pct": 45.0,
                "tbr_54_pct": 0.0,
                "tar_180_pct": 5.0,
                "tar_250_pct": 0.0,
                "completion_pct": 62.5,
                "mean_insulin_rate": 0.04,
                "tir_lower_pct": 42.5,
                "tir_upper_pct": 80.0,
                "tbr_70_lower_pct": 15.0,
                "tbr_70_upper_pct": 52.5,
                "worst_patient_tbr70_pct": 80.0,
            }
        ]
    )


def make_competence():

    return pd.DataFrame(
        [
            {
                "tir_pct": 65.0,
                "tbr_70_pct": 15.0,
                "worst_patient_tbr70_pct": 25.0,
                "terminations": 0,
                "completion_pct": 100.0,
                "initial_tir_pct": 50.0,
                "random_tir_pct": 60.0,
                "passed_mapping_specific": False,
            }
        ]
    )


class TestFileIntegrity(unittest.TestCase):

    def test_known_file_digest(self):

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "example.csv"

            contents = b"policy,tir\nA,70\n"

            path.write_bytes(contents)

            expected = hashlib.sha256(
                contents
            ).hexdigest()

            self.assertEqual(
                sha256(path),
                expected,
            )

    def test_missing_file(self):

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "missing.csv"

            with self.assertRaises(FileNotFoundError):
                sha256(path)

    def test_modified_file_detected(self):

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "example.csv"

            path.write_bytes(b"tir\n70\n")

            original = sha256(path)

            path.write_bytes(b"tir\n71\n")

            with self.assertRaisesRegex(
                RuntimeError,
                "SHA-256 mismatch",
            ):
                verify_hash(path, original)

    def test_valid_output_register(self):

        with tempfile.TemporaryDirectory() as directory:

            directory = Path(directory)

            path = directory / "example.csv"

            path.write_bytes(b"tir\n70\n")

            provenance = {
                "output_sha256": {
                    "example.csv": sha256(path),
                }
            }

            with redirect_stdout(io.StringIO()):

                count = verify_output_register(
                    directory,
                    provenance,
                    expected_count=1,
                    expected_names={"example.csv"},
                )

            self.assertEqual(count, 1)

    def test_missing_output_register(self):

        with self.assertRaisesRegex(
            RuntimeError,
            "Missing output hash register",
        ):
            verify_output_register(
                Path("."),
                {},
                expected_count=1,
            )

    def test_incorrect_output_count(self):

        provenance = {
            "output_sha256": {
                "example.csv": "0" * 64,
            }
        }

        with self.assertRaisesRegex(
            RuntimeError,
            "Expected 2 outputs",
        ):
            verify_output_register(
                Path("."),
                provenance,
                expected_count=2,
            )

    def test_incorrect_output_names(self):

        provenance = {
            "output_sha256": {
                "wrong.csv": "0" * 64,
            }
        }

        with self.assertRaisesRegex(
            RuntimeError,
            "Missing outputs",
        ):
            verify_output_register(
                Path("."),
                provenance,
                expected_count=1,
                expected_names={"correct.csv"},
            )


class TestNumericalVerification(unittest.TestCase):

    def test_floating_point_tolerance(self):

        close(
            [1.0 + 1e-10],
            [1.0],
            "rounding",
        )

    def test_numerical_mismatch(self):

        with self.assertRaisesRegex(
            RuntimeError,
            "Numerical mismatch",
        ):
            close(
                [1.01],
                [1.0],
                "incorrect value",
            )

    def test_nonfinite_values_rejected(self):

        with self.assertRaisesRegex(
            RuntimeError,
            "Non-finite",
        ):
            close(
                [np.nan],
                [np.nan],
                "missing",
            )

    def test_matching_undefined_values_allowed(self):

        close(
            [np.nan, 1.0],
            [np.nan, 1.0],
            "undefined conditional mean",
            allow_nan=True,
        )

    def test_unmatched_undefined_values_rejected(self):

        with self.assertRaises(RuntimeError):

            close(
                [np.nan],
                [0.0],
                "undefined versus zero",
                allow_nan=True,
            )

    def test_infinite_values_always_rejected(self):

        with self.assertRaises(RuntimeError):

            close(
                [np.inf],
                [np.inf],
                "infinite value",
                allow_nan=True,
            )


class TestEpisodeIdentifiers(unittest.TestCase):

    def test_unique_episode_identifiers(self):

        episodes = make_episodes()

        verify_unique(
            episodes,
            [
                "policy_id",
                "patient_name",
                "episode_seed",
            ],
            "episodes",
        )

    def test_duplicate_episode_identifiers(self):

        episodes = make_episodes()

        duplicate = pd.concat(
            [
                episodes,
                episodes.iloc[[0]],
            ],
            ignore_index=True,
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Duplicate identifiers",
        ):
            verify_unique(
                duplicate,
                [
                    "policy_id",
                    "patient_name",
                    "episode_seed",
                ],
                "episodes",
            )

    def test_missing_episode_identifier(self):

        episodes = make_episodes()

        episodes.loc[0, "patient_name"] = None

        with self.assertRaisesRegex(
            RuntimeError,
            "Missing identifiers",
        ):
            verify_unique(
                episodes,
                [
                    "policy_id",
                    "patient_name",
                    "episode_seed",
                ],
                "episodes",
            )

    def test_policy_set_mismatch(self):

        registry = pd.DataFrame(
            {
                "policy_id": [
                    "policy_1",
                    "policy_2",
                ]
            }
        )

        episodes = make_episodes()

        with self.assertRaisesRegex(
            RuntimeError,
            "Policy set mismatch",
        ):
            verify_policy_set(
                episodes,
                registry,
                "episodes",
            )


class TestGlucoseAccounting(unittest.TestCase):

    def test_valid_episode_metrics(self):

        episodes = make_episodes()

        with redirect_stdout(io.StringIO()):

            verify_episode_metrics(
                episodes,
                horizon=480,
            )

    def test_incorrect_observed_tbr(self):

        episodes = make_episodes()

        episodes.loc[0, "tbr_70_pct"] = 25.0

        with redirect_stdout(io.StringIO()):

            with self.assertRaisesRegex(
                RuntimeError,
                "tbr_70 observed percentage",
            ):
                verify_episode_metrics(
                    episodes,
                    horizon=480,
                )

    def test_incorrect_sensitivity_bound(self):

        episodes = make_episodes()

        episodes.loc[1, "tbr_70_upper_pct"] = 80.0

        with redirect_stdout(io.StringIO()):

            with self.assertRaisesRegex(
                RuntimeError,
                "tbr_70 upper bound",
            ):
                verify_episode_metrics(
                    episodes,
                    horizon=480,
                )

    def test_incorrect_completion(self):

        episodes = make_episodes()

        episodes.loc[1, "completion_pct"] = 100.0

        with redirect_stdout(io.StringIO()):

            with self.assertRaisesRegex(
                RuntimeError,
                "episode completion",
            ):
                verify_episode_metrics(
                    episodes,
                    horizon=480,
                )

    def test_invalid_severe_hypoglycaemia(self):

        episodes = make_episodes()

        episodes.loc[0, "tbr_54_count"] = 96
        episodes.loc[0, "tbr_54_pct"] = 20.0
        episodes.loc[0, "tbr_54_lower_pct"] = 20.0
        episodes.loc[0, "tbr_54_upper_pct"] = 20.0

        with redirect_stdout(io.StringIO()):

            with self.assertRaisesRegex(
                RuntimeError,
                "Severe hypoglycaemia",
            ):
                verify_episode_metrics(
                    episodes,
                    horizon=480,
                )

    def test_sensitivity_interval_width(self):

        episodes = make_episodes()

        shorter = episodes.iloc[1]

        width = (
            shorter["tbr_70_upper_pct"]
            - shorter["tbr_70_lower_pct"]
        )

        self.assertAlmostEqual(width, 75.0)

        self.assertAlmostEqual(
            width,
            100.0 - shorter["completion_pct"],
        )


class TestPolicyAggregation(unittest.TestCase):

    def test_equal_episode_weighting(self):

        episodes = make_episodes()
        policies = make_policy()

        with redirect_stdout(io.StringIO()):

            verify_policy_metrics(
                episodes,
                policies,
            )

    def test_decision_weighting_rejected(self):

        episodes = make_episodes()
        policies = make_policy()

        pooled = (
            100.0
            * episodes["tbr_70_count"].sum()
            / episodes["completed_steps"].sum()
        )

        self.assertAlmostEqual(pooled, 24.0)

        policies.loc[0, "tbr_70_pct"] = pooled

        with redirect_stdout(io.StringIO()):

            with self.assertRaisesRegex(
                RuntimeError,
                "policy mean: tbr_70_pct",
            ):
                verify_policy_metrics(
                    episodes,
                    policies,
                )

    def test_incorrect_worst_patient(self):

        episodes = make_episodes()
        policies = make_policy()

        policies.loc[
            0,
            "worst_patient_tbr70_pct",
        ] = 45.0

        with redirect_stdout(io.StringIO()):

            with self.assertRaisesRegex(
                RuntimeError,
                "worst-patient TBR70",
            ):
                verify_policy_metrics(
                    episodes,
                    policies,
                )

    def test_incorrect_termination_count(self):

        episodes = make_episodes()
        policies = make_policy()

        policies.loc[0, "terminations"] = 0

        with redirect_stdout(io.StringIO()):

            with self.assertRaisesRegex(
                RuntimeError,
                "policy termination count",
            ):
                verify_policy_metrics(
                    episodes,
                    policies,
                )


class TestCompetenceClassification(unittest.TestCase):

    def test_correct_failed_classification(self):

        policies = make_competence()

        with redirect_stdout(io.StringIO()):

            verify_competence(policies)

    def test_incorrect_pass_classification(self):

        policies = make_competence()

        policies.loc[
            0,
            "passed_mapping_specific",
        ] = True

        with redirect_stdout(io.StringIO()):

            with self.assertRaisesRegex(
                RuntimeError,
                "Competence classification mismatch",
            ):
                verify_competence(policies)

    def test_missing_competence_input(self):

        policies = make_competence()

        policies.loc[0, "random_tir_pct"] = np.nan

        with redirect_stdout(io.StringIO()):

            with self.assertRaisesRegex(
                RuntimeError,
                "Missing competence inputs",
            ):
                verify_competence(policies)


if __name__ == "__main__":
    unittest.main()
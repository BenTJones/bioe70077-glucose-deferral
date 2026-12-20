import argparse
import json

import numpy as np
import pandas as pd

from scripts.train_glucose import root, load_json, sha256


EXPECTED_EXPERIMENTS = {
    "EXP-7B",
    "EXP-7D",
    "EXP-7E",
    "EXP-7F",
    "EXP-7G",
    "EXP-7H",
}


GLUCOSE_METRICS = [
    "tir_pct",
    "tbr_70_pct",
    "tbr_54_pct",
    "tar_180_pct",
    "tar_250_pct",
]


def verify_output_hashes(directory, provenance):

    hashes = provenance.get("output_sha256")

    if hashes is None:
        return {
            "status": "no_recorded_output_hashes",
            "verified_files": 0,
        }

    if not hashes:
        raise RuntimeError("Empty output hash register")

    for name, expected in hashes.items():

        path = directory / name

        if not path.is_file():
            raise RuntimeError(f"Missing output: {path}")

        actual = sha256(path)

        if actual != expected:
            raise RuntimeError(f"Output hash mismatch: {path}")

    return {
        "status": "passed",
        "verified_files": len(hashes),
    }


def validate_metrics(frame, horizon):

    required = GLUCOSE_METRICS + [
        "completed_steps",
        "expected_steps",
        "completion_pct",
        "terminated",
    ]

    missing = set(required) - set(frame.columns)

    if missing:
        raise RuntimeError(
            f"Missing metric columns: {sorted(missing)}"
        )

    values = frame[GLUCOSE_METRICS].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise RuntimeError("Non-finite glucose metrics")

    if (values < 0).any() or (values > 100).any():
        raise RuntimeError("Glucose percentages outside bounds")

    total = (
        frame["tir_pct"]
        + frame["tbr_70_pct"]
        + frame["tar_180_pct"]
    )

    np.testing.assert_allclose(
        total.to_numpy(),
        100.0,
        atol=1e-8,
        rtol=0,
    )

    if (
        frame["tbr_54_pct"]
        > frame["tbr_70_pct"] + 1e-8
    ).any():
        raise RuntimeError("Inconsistent hypoglycaemia metrics")

    if (
        frame["tar_250_pct"]
        > frame["tar_180_pct"] + 1e-8
    ).any():
        raise RuntimeError("Inconsistent hyperglycaemia metrics")

    steps = frame["completed_steps"].to_numpy(dtype=float)

    if not np.isfinite(steps).all():
        raise RuntimeError("Non-finite episode length")

    if (steps <= 0).any() or (steps > horizon).any():
        raise RuntimeError("Invalid completed episode length")

    if (steps != np.floor(steps)).any():
        raise RuntimeError("Non-integer episode length")

    if not (frame["expected_steps"] == horizon).all():
        raise RuntimeError("Unexpected evaluation horizon")

    np.testing.assert_allclose(
        frame["completion_pct"].to_numpy(),
        100.0 * steps / horizon,
        atol=1e-8,
        rtol=0,
    )


def validate_validation_grid(frame, spec, group_columns):

    expected = {
        (patient, seed)
        for patient in spec["validation_patients"]
        for seed in spec["validation_episode_seeds"]
    }

    keys = [
        "patient_name",
        "episode_seed",
    ]

    if frame.duplicated(group_columns + keys).any():
        raise RuntimeError("Duplicate evaluation episodes")

    groups = frame.groupby(
        group_columns,
        dropna=False,
    )

    for group, episodes in groups:

        actual = set(
            episodes[keys].itertuples(
                index=False,
                name=None,
            )
        )

        if actual != expected:
            raise RuntimeError(
                f"Incorrect validation grid: {group}"
            )

        if len(episodes) != len(expected):
            raise RuntimeError(
                f"Incorrect episode count: {group}"
            )


def extract_source_records(provenance):

    records = provenance.get("sources", [])

    if not isinstance(records, list):
        raise RuntimeError("Unexpected provenance schema")

    return records


def audit_source(experiment, directory, spec):

    if not directory.is_dir():
        raise RuntimeError(f"Missing source directory: {directory}")

    provenance_path = directory / "provenance.json"
    episode_path = directory / "episodes.csv"

    provenance = load_json(provenance_path)

    hash_result = verify_output_hashes(
        directory,
        provenance,
    )

    episodes = pd.read_csv(episode_path)

    if episodes.empty:
        raise RuntimeError("Empty episode results")

    validate_metrics(
        episodes,
        spec["expected_horizon"],
    )

    if experiment == "EXP-7D":

        group_columns = [
            "architecture",
            "training_seed",
            "controller",
        ]

    elif experiment in {
        "EXP-7E",
        "EXP-7F",
        "EXP-7G",
        "EXP-7H",
    }:

        group_columns = [
            "condition",
            "training_seed",
            "controller",
        ]

    else:

        group_columns = None

    if group_columns is not None:

        validate_validation_grid(
            episodes,
            spec,
            group_columns,
        )

    records = extract_source_records(provenance)

    checkpoint_records = []

    for record in records:

        checkpoint = record.get("checkpoint_sha256")

        if checkpoint is not None:

            checkpoint_records.append({
                "condition": record.get("condition"),
                "architecture": record.get("architecture"),
                "training_seed": record.get(
                    "training_seed",
                    record.get("seed"),
                ),
                "training_run": record.get("training_run"),
                "checkpoint_sha256": checkpoint,
            })

    result = {
        "experiment": experiment,
        "directory": directory.relative_to(root).as_posix(),
        "episode_count": len(episodes),
        "decision_count": int(
            episodes["completed_steps"].sum()
        ),
        "patients": sorted(
            episodes["patient_name"].unique().tolist()
        ),
        "controllers": sorted(
            episodes["controller"].unique().tolist()
        ),
        "episode_sha256": sha256(episode_path),
        "provenance_sha256": sha256(provenance_path),
        "hash_verification": hash_result,
        "checkpoint_records": checkpoint_records,
        "source_record_count": len(records),
    }

    print(f"\n{experiment}")
    print("Directory:", result["directory"])
    print("Episodes:", result["episode_count"])
    print("Decisions:", result["decision_count"])
    print("Patients:", result["patients"])
    print("Controllers:", result["controllers"])
    print("Hash verification:", hash_result)

    for column in (
        "architecture",
        "condition",
        "training_seed",
        "evaluation_type",
    ):

        if column in episodes:

            print(
                column + ":",
                episodes[column].unique().tolist(),
            )

    print("Provenance keys:", list(provenance))
    print("Source records:", len(records))

    if records:
        print("First source record keys:", list(records[0]))

    print("Checkpoint records:", len(checkpoint_records))

    return result


def audit_sources(spec):

    if spec["experiment_id"] != "RECOVERY-SUMMARY":
        raise RuntimeError("Unexpected experiment identifier")

    if set(spec["sources"]) != EXPECTED_EXPERIMENTS:
        raise RuntimeError("Incomplete source register")

    results = []

    for experiment, path in spec["sources"].items():

        result = audit_source(
            experiment,
            root / path,
            spec,
        )

        results.append(result)

    return results


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True,
    )

    args = parser.parse_args()

    spec = load_json(root / args.config)

    results = audit_sources(spec)

    print("\nSOURCE AUDIT SUMMARY")

    for result in results:

        print(
            result["experiment"],
            result["episode_count"],
            result["hash_verification"]["status"],
        )

    print("\nCHECKPOINT REGISTER")

    for result in results:

        print("\n", result["experiment"])

        for record in result["checkpoint_records"]:

            print(json.dumps(record))

    print("\nSource audit completed")


if __name__ == "__main__":
    main()
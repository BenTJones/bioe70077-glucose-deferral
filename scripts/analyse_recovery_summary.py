import argparse
import subprocess
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from scripts.train_glucose import (
    root,
    load_json,
    save_json,
    sha256,
)

from scripts.audit_recovery_sources import (
    audit_sources,
    validate_validation_grid,
    validate_metrics,
)


METRICS = [
    "tir_pct",
    "tbr_70_pct",
    "tbr_54_pct",
    "tar_180_pct",
    "tar_250_pct",
    "completion_pct",
    "mean_insulin_rate",
    "tir_lower_pct",
    "tir_upper_pct",
    "tbr_70_lower_pct",
    "tbr_70_upper_pct",
]


PAIR_KEYS = [
    "patient_name",
    "episode_seed",
]


PAIR_METADATA = [
    "gymnasium_seed",
    "initial_bg",
    "patient_component_seed",
    "sensor_component_seed",
    "scenario_component_seed",
]


EXPECTED_NEW_POLICIES = {
    "EXP-7B": 2,
    "EXP-7D": 10,
    "EXP-7E": 3,
    "EXP-7F": 9,
    "EXP-7G": 3,
    "EXP-7H": 3,
}


EXPECTED_CONDITIONS = {
    "EXP-7D": ["MLP", "LSTM"],
    "EXP-7E": ["lambda_095", "lambda_097"],
    "EXP-7F": ["F0", "F1", "F2", "F3"],
    "EXP-7G": ["absolute", "relative"],
    "EXP-7H": ["short", "long"],
}


COMPARISONS = [
    ("EXP-7D", "MLP", "LSTM"),
    ("EXP-7E", "lambda_095", "lambda_097"),
    ("EXP-7F", "F0", "F1"),
    ("EXP-7F", "F0", "F2"),
    ("EXP-7F", "F0", "F3"),
    ("EXP-7G", "absolute", "relative"),
    ("EXP-7H", "short", "long"),
]


def git(*args):

    return subprocess.check_output(
        ["git", *args],
        cwd=root,
        text=True,
    ).strip()


def normalise_path(path):

    return str(path).replace("\\", "/")


def verify_hash(path, expected):

    if not path.is_file():
        raise RuntimeError(f"Missing file: {path}")

    actual = sha256(path)

    if actual != expected:
        raise RuntimeError(f"Hash mismatch: {path}")

    return actual


def register_training(registry, record):

    run_path = normalise_path(record["training_run"])
    directory = root / run_path

    checkpoint_hash = record["checkpoint_sha256"]

    summary_path = directory / "summary.json"

    if run_path in registry:

        previous = registry[run_path]

        if previous["checkpoint_sha256"] != checkpoint_hash:
            raise RuntimeError(
                f"Inconsistent checkpoint identity: {run_path}"
            )

        if previous["training_seed"] != int(record["seed"]):
            raise RuntimeError(
                f"Inconsistent training seed: {run_path}"
            )

        return previous

    summary = load_json(summary_path)

    if summary["run_id"] != directory.name:
        raise RuntimeError("Training run ID mismatch")

    if int(summary["seed"]) != int(record["seed"]):
        raise RuntimeError("Training seed mismatch")

    requested = int(summary["requested_timesteps"])
    actual = int(summary["actual_timesteps"])

    if requested != actual:
        raise RuntimeError("Training budget mismatch")

    origin = run_path.split("/")[2]

    expected_budget = (
        2015232 if origin == "EXP-7H" else 251904
    )

    if actual != expected_budget:
        raise RuntimeError(
            f"Unexpected training budget: {run_path}"
        )

    runtime = float(summary["training_runtime_seconds"])

    if not np.isfinite(runtime) or runtime <= 0:
        raise RuntimeError("Invalid training runtime")

    if "training_runtime_seconds" in record:

        np.testing.assert_allclose(
            runtime,
            record["training_runtime_seconds"],
            atol=1e-8,
            rtol=0,
        )

    if "training_summary_sha256" in record:

        verify_hash(
            summary_path,
            record["training_summary_sha256"],
        )

    verify_hash(
        directory / summary["final_checkpoint"],
        checkpoint_hash,
    )

    verify_hash(
        directory / "initial_model.zip",
        record["initial_checkpoint_sha256"],
    )

    provenance_path = directory / "provenance.json"

    provenance = load_json(provenance_path)

    if provenance["git_commit"] != record["training_commit"]:
        raise RuntimeError("Training commit mismatch")

    if "training_provenance_sha256" in record:

        verify_hash(
            provenance_path,
            record["training_provenance_sha256"],
        )

    result = {
        "policy_id": run_path,
        "origin_experiment": origin,
        "training_run": run_path,
        "training_seed": int(summary["seed"]),
        "checkpoint_sha256": checkpoint_hash,
        "initial_checkpoint_sha256": (
            record["initial_checkpoint_sha256"]
        ),
        "training_commit": provenance["git_commit"],
        "actual_timesteps": actual,
        "training_runtime_seconds": runtime,
        "worker_hours": runtime / 3600.0,
        "training_summary_sha256": sha256(summary_path),
        "training_provenance_sha256": sha256(
            provenance_path
        ),
    }

    registry[run_path] = result

    return result


def verify_registry(registry):

    frame = pd.DataFrame(registry.values())

    if frame["policy_id"].duplicated().any():
        raise RuntimeError("Duplicate training run")

    if frame["checkpoint_sha256"].duplicated().any():
        raise RuntimeError(
            "Identical checkpoint assigned to distinct runs"
        )

    counts = (
        frame.groupby("origin_experiment")
        .size()
        .to_dict()
    )

    if counts != EXPECTED_NEW_POLICIES:
        raise RuntimeError(
            f"Unexpected unique policy counts: {counts}"
        )

    if len(frame) != 30:
        raise RuntimeError("Expected 30 unique recovery policies")

    if frame["actual_timesteps"].sum() != 12847104:
        raise RuntimeError("Unexpected total training budget")

    return frame


def verify_episode_pair(control, candidate):

    left = control.sort_values(PAIR_KEYS)
    right = candidate.sort_values(PAIR_KEYS)

    if left.duplicated(PAIR_KEYS).any():
        raise RuntimeError("Duplicate control episode")

    if right.duplicated(PAIR_KEYS).any():
        raise RuntimeError("Duplicate candidate episode")

    if (
        left[PAIR_KEYS].values.tolist()
        != right[PAIR_KEYS].values.tolist()
    ):
        raise RuntimeError("Episode pairing mismatch")

    for column in PAIR_METADATA:

        if column == "initial_bg":

            np.testing.assert_allclose(
                left[column].to_numpy(dtype=float),
                right[column].to_numpy(dtype=float),
                atol=1e-8,
                rtol=0,
            )

        else:

            if (
                left[column].tolist()
                != right[column].tolist()
            ):
                raise RuntimeError(
                    f"Pair metadata mismatch: {column}"
                )


def verify_reused_evaluation(previous, current):

    verify_episode_pair(previous, current)

    left = previous.sort_values(PAIR_KEYS)
    right = current.sort_values(PAIR_KEYS)

    for column in METRICS:

        np.testing.assert_allclose(
            left[column].to_numpy(dtype=float),
            right[column].to_numpy(dtype=float),
            atol=1e-8,
            rtol=0,
        )

    for column in [
        "completed_steps",
        "terminated",
        "truncated",
    ]:

        if left[column].tolist() != right[column].tolist():
            raise RuntimeError(
                f"Reused evaluation mismatch: {column}"
            )


def collect_single_patient(
    directory,
    spec,
    registry,
):

    provenance = load_json(
        directory / "provenance.json"
    )

    episodes = pd.read_csv(
        directory / "episodes.csv"
    )

    records = provenance["source_runs"]

    if set(records) != {"R0", "R1"}:
        raise RuntimeError("Unexpected EXP-7B source runs")

    validation = episodes.loc[
        episodes["evaluation_type"]
        == "patient_generalisation"
    ].copy()

    validate_validation_grid(
        validation,
        spec,
        ["controller"],
    )

    development = episodes.loc[
        episodes["evaluation_type"]
        == "scenario_generalisation"
    ].copy()

    expected = {
        ("adult#001", seed)
        for seed in spec["validation_episode_seeds"]
    }

    for controller, group in development.groupby(
        "controller"
    ):

        actual = set(
            group[PAIR_KEYS].itertuples(
                index=False,
                name=None,
            )
        )

        if actual != expected or len(group) != len(expected):
            raise RuntimeError(
                f"Incorrect EXP-7B development grid: "
                f"{controller}"
            )

    frames = []

    for condition, source in records.items():

        record = {
            "training_run": source["run_directory"],
            "seed": 7101,
            "training_commit": source["training_commit"],
            "checkpoint_sha256": (
                source["checkpoint_sha256"]["final_model.zip"]
            ),
            "initial_checkpoint_sha256": (
                source["checkpoint_sha256"]["initial_model.zip"]
            ),
            "training_summary_sha256": (
                source["training_summary_sha256"]
            ),
            "training_provenance_sha256": (
                source["training_provenance_sha256"]
            ),
        }

        training = register_training(
            registry,
            record,
        )

        for scope, data in [
            ("validation", validation),
            ("training_patient_new_scenarios", development),
        ]:

            group = data.loc[
                data["controller"].isin([
                    condition + "_final",
                    condition + "_initial",
                    "random",
                    "reference",
                ])
            ].copy()

            group["controller"] = (
                group["controller"].replace({
                    condition + "_final": "ppo",
                    condition + "_initial": "initial_ppo",
                })
            )

            group["experiment"] = "EXP-7B"
            group["condition"] = condition
            group["training_seed"] = 7101
            group["policy_id"] = training["policy_id"]
            group["scope"] = scope

            frames.append(group)

    return frames


def collect_population(
    experiment,
    directory,
    spec,
    registry,
):

    provenance = load_json(
        directory / "provenance.json"
    )

    episodes = pd.read_csv(
        directory / "episodes.csv"
    )

    if experiment == "EXP-7D":

        episodes = episodes.rename(
            columns={"architecture": "condition"}
        )

    conditions = EXPECTED_CONDITIONS[experiment]

    if set(episodes["condition"]) != set(conditions):
        raise RuntimeError(
            f"Unexpected conditions: {experiment}"
        )

    expected_seeds = (
        {7201, 7202, 7203, 7204, 7205}
        if experiment == "EXP-7D"
        else {7201, 7202, 7203}
    )

    source_index = {}

    for source in provenance["sources"]:

        condition = source.get(
            "condition",
            source.get("architecture"),
        )

        seed = int(
            source.get("training_seed", source.get("seed"))
        )

        record = dict(source)
        record["seed"] = seed

        training = register_training(
            registry,
            record,
        )

        if condition == "common_random_source":

            if experiment != "EXP-7H":
                raise RuntimeError(
                    "Unexpected common-random source"
                )

            continue

        key = (condition, seed)

        if key in source_index:
            raise RuntimeError(
                f"Duplicate source record: {key}"
            )

        source_index[key] = training

    expected_keys = {
        (condition, seed)
        for condition in conditions
        for seed in expected_seeds
    }

    if set(source_index) != expected_keys:
        raise RuntimeError(
            f"Incomplete source register: {experiment}"
        )

    frames = []

    for key, group in episodes.groupby(
        ["condition", "training_seed"]
    ):

        condition, seed = key

        training = source_index[
            (condition, int(seed))
        ]

        group = group.copy()

        if set(group["controller"]) != {
            "ppo",
            "initial_ppo",
            "random",
            "reference",
        }:
            raise RuntimeError("Missing evaluation comparator")

        validate_validation_grid(
            group,
            spec,
            ["controller"],
        )

        group["experiment"] = experiment
        group["policy_id"] = training["policy_id"]
        group["scope"] = "validation"

        frames.append(group)

    return frames


def collect_sources(spec):

    registry = {}
    frames = []

    for experiment, path in spec["sources"].items():

        directory = root / path

        if experiment == "EXP-7B":

            groups = collect_single_patient(
                directory,
                spec,
                registry,
            )

        else:

            groups = collect_population(
                experiment,
                directory,
                spec,
                registry,
            )

        frames.extend(groups)

    episodes = pd.concat(
        frames,
        ignore_index=True,
    )

    training = verify_registry(registry)

    final = episodes.loc[
        episodes["controller"] == "ppo"
    ].copy()

    validation = final.loc[
        final["scope"] == "validation"
    ].copy()

    unique_frames = []

    for policy_id, group in validation.groupby(
        "policy_id"
    ):

        appearances = list(
            group.groupby(
                ["experiment", "condition"]
            )
        )

        _, original = appearances[0]

        for _, reused in appearances[1:]:

            verify_reused_evaluation(
                original,
                reused,
            )

        unique_frames.append(original.copy())

    unique_validation = pd.concat(
        unique_frames,
        ignore_index=True,
    )

    if len(unique_validation) != 600:
        raise RuntimeError(
            "Expected 600 unique final-policy validation episodes"
        )

    return (
        episodes,
        unique_validation,
        training,
    )


def episode_summary(frame):

    result = {
        column: float(frame[column].mean())
        for column in METRICS
    }

    result["episodes"] = len(frame)

    result["terminations"] = int(
        frame["terminated"].sum()
    )

    result["decisions"] = int(
        frame["completed_steps"].sum()
    )

    result["worst_patient_tbr70_pct"] = float(
        frame.groupby("patient_name")[
            "tbr_70_pct"
        ].mean().max()
    )

    return result


def competence(result, initial_tir, random_tir):

    return bool(
        result["tir_pct"] >= 70.0
        and result["tbr_70_pct"] <= 10.0
        and result["worst_patient_tbr70_pct"] <= 20.0
        and result["terminations"] == 0
        and np.isclose(
            result["completion_pct"],
            100.0,
            atol=1e-8,
            rtol=0,
        )
        and result["tir_pct"] > initial_tir
        and result["tir_pct"] > random_tir
    )


def summarise_policies(episodes, training):

    keys = [
        "experiment",
        "condition",
        "training_seed",
        "policy_id",
        "scope",
    ]

    rows = []
    patient_rows = []

    for key, group in episodes.groupby(keys):

        identity = dict(zip(keys, key))

        final = group.loc[
            group["controller"] == "ppo"
        ]

        initial = group.loc[
            group["controller"] == "initial_ppo"
        ]

        random = group.loc[
            group["controller"] == "random"
        ]

        reference = group.loc[
            group["controller"] == "reference"
        ]

        for comparator in [
            initial,
            random,
            reference,
        ]:

            verify_episode_pair(
                final,
                comparator,
            )

        result = episode_summary(final)

        initial_tir = float(
            initial["tir_pct"].mean()
        )

        random_tir = float(
            random["tir_pct"].mean()
        )

        reference_tir = float(
            reference["tir_pct"].mean()
        )

        result.update({
            "initial_tir_pct": initial_tir,
            "random_tir_pct": random_tir,
            "reference_tir_pct": reference_tir,
            "tir_gain_over_initial": (
                result["tir_pct"] - initial_tir
            ),
            "tir_gain_over_random": (
                result["tir_pct"] - random_tir
            ),
            "tir_gap_to_reference": (
                result["tir_pct"] - reference_tir
            ),
        })

        result["passed_mapping_specific"] = competence(
            result,
            initial_tir,
            random_tir,
        )

        if identity["scope"] == "validation":

            if identity["experiment"] == "EXP-7B":

                result["common_random_tir_pct"] = np.nan
                result["passed_common"] = np.nan

            else:

                common = episodes.loc[
                    (episodes["experiment"] == "EXP-7D")
                    & (episodes["condition"] == "LSTM")
                    & (
                        episodes["training_seed"]
                        == identity["training_seed"]
                    )
                    & (episodes["controller"] == "random")
                ]

                verify_episode_pair(
                    final,
                    common,
                )

                common_tir = float(
                    common["tir_pct"].mean()
                )

                result["common_random_tir_pct"] = common_tir

                result["passed_common"] = (
                    result["passed_mapping_specific"]
                    and result["tir_pct"] > common_tir
                )

        else:

            result["common_random_tir_pct"] = np.nan
            result["passed_common"] = np.nan

        rows.append({
            **identity,
            **result,
        })

        for patient, data in final.groupby(
            "patient_name"
        ):

            patient_rows.append({
                **identity,
                "patient_name": patient,
                **episode_summary(data),
            })

    policies = pd.DataFrame(rows)

    policies = policies.merge(
        training[
            [
                "policy_id",
                "origin_experiment",
                "actual_timesteps",
                "worker_hours",
                "checkpoint_sha256",
            ]
        ],
        on="policy_id",
        how="left",
        validate="many_to_one",
    )

    policies["historical_control"] = (
        policies["experiment"]
        != policies["origin_experiment"]
    )

    return (
        policies,
        pd.DataFrame(patient_rows),
    )


def summarise_conditions(policies):

    rows = []

    for key, group in policies.groupby(
        ["experiment", "condition", "scope"]
    ):

        experiment, condition, scope = key

        row = {
            "experiment": experiment,
            "condition": condition,
            "scope": scope,
            "training_replicates": len(group),
            "unique_policies": group["policy_id"].nunique(),
            "historical_controls": int(
                group["historical_control"].sum()
            ),
            "terminations": int(
                group["terminations"].sum()
            ),
            "passed_mapping_specific": int(
                group["passed_mapping_specific"].sum()
            ),
        }

        common = group["passed_common"].dropna()

        row["passed_common"] = (
            int(common.sum())
            if len(common) == len(group)
            else np.nan
        )

        for metric in METRICS:

            row[f"mean_{metric}"] = float(
                group[metric].mean()
            )

            row[f"sd_{metric}"] = float(
                group[metric].std(ddof=1)
            )

        rows.append(row)

    return pd.DataFrame(rows)


def paired_effects(policies, episodes):

    rows = []

    validation = policies.loc[
        policies["scope"] == "validation"
    ]

    for experiment, control, candidate in COMPARISONS:

        subset = validation.loc[
            validation["experiment"] == experiment
        ]

        left = subset.loc[
            subset["condition"] == control
        ].set_index("training_seed")

        right = subset.loc[
            subset["condition"] == candidate
        ].set_index("training_seed")

        if set(left.index) != set(right.index):
            raise RuntimeError("Unmatched training seeds")

        for seed in sorted(left.index):

            a = left.loc[seed]
            b = right.loc[seed]

            control_episodes = episodes.loc[
                (episodes["experiment"] == experiment)
                & (episodes["condition"] == control)
                & (episodes["training_seed"] == seed)
                & (episodes["controller"] == "ppo")
            ]

            candidate_episodes = episodes.loc[
                (episodes["experiment"] == experiment)
                & (episodes["condition"] == candidate)
                & (episodes["training_seed"] == seed)
                & (episodes["controller"] == "ppo")
            ]

            verify_episode_pair(
                control_episodes,
                candidate_episodes,
            )

            row = {
                "experiment": experiment,
                "control": control,
                "candidate": candidate,
                "training_seed": int(seed),
                "control_policy_id": a["policy_id"],
                "candidate_policy_id": b["policy_id"],
            }

            for metric in METRICS + ["terminations"]:

                row[f"control_{metric}"] = a[metric]
                row[f"candidate_{metric}"] = b[metric]

                row[f"delta_{metric}"] = (
                    b[metric] - a[metric]
                )

            row["delta_tir_lower"] = (
                b["tir_lower_pct"] - a["tir_upper_pct"]
            )

            row["delta_tir_upper"] = (
                b["tir_upper_pct"] - a["tir_lower_pct"]
            )

            row["delta_tbr70_lower"] = (
                b["tbr_70_lower_pct"]
                - a["tbr_70_upper_pct"]
            )

            row["delta_tbr70_upper"] = (
                b["tbr_70_upper_pct"]
                - a["tbr_70_lower_pct"]
            )

            row["joint_improvement"] = bool(
                row["delta_tir_pct"] > 0
                and row["delta_tbr_70_pct"] < 0
            )

            rows.append(row)

    return pd.DataFrame(rows)


def summarise_effects(contrasts):

    rows = []

    for key, group in contrasts.groupby(
        ["experiment", "control", "candidate"]
    ):

        experiment, control, candidate = key

        row = {
            "experiment": experiment,
            "control": control,
            "candidate": candidate,
            "paired_seeds": len(group),
            "joint_improvement_seeds": int(
                group["joint_improvement"].sum()
            ),
        }

        for column in group.columns:

            if column.startswith("delta_"):

                row[f"mean_{column}"] = float(
                    group[column].mean()
                )

                row[f"sd_{column}"] = float(
                    group[column].std(ddof=1)
                )

        rows.append(row)

    return pd.DataFrame(rows)


def factorial_effects(policies):

    frame = policies.loc[
        (policies["experiment"] == "EXP-7F")
        & (policies["scope"] == "validation")
    ]

    rows = []

    for seed, group in frame.groupby(
        "training_seed"
    ):

        values = group.set_index("condition")

        if set(values.index) != {"F0", "F1", "F2", "F3"}:
            raise RuntimeError("Incomplete factorial design")

        for metric in METRICS:

            f0 = float(values.loc["F0", metric])
            f1 = float(values.loc["F1", metric])
            f2 = float(values.loc["F2", metric])
            f3 = float(values.loc["F3", metric])

            rows.append({
                "training_seed": int(seed),
                "metric": metric,
                "curvature_main_effect": (
                    (f1 - f0) + (f3 - f2)
                ) / 2.0,
                "ceiling_main_effect": (
                    (f2 - f0) + (f3 - f1)
                ) / 2.0,
                "interaction": (
                    (f3 - f2) - (f1 - f0)
                ),
            })

    return pd.DataFrame(rows)


def summarise_compute(training):

    result = (
        training.groupby("origin_experiment")
        .agg(
            unique_policies=("policy_id", "size"),
            transitions=("actual_timesteps", "sum"),
            runtime_seconds=(
                "training_runtime_seconds",
                "sum",
            ),
            worker_hours=("worker_hours", "sum"),
        )
        .reset_index()
    )

    return result


def load_nominal(spec):

    directory = root / spec["sources"]["EXP-7G"]

    episodes = pd.read_csv(
        directory / "nominal_episodes.csv"
    )

    validate_metrics(
        episodes,
        spec["expected_horizon"],
    )

    episodes["comparison"] = "nominal_basal"

    validate_validation_grid(
        episodes,
        spec,
        ["comparison"],
    )

    rows = [{
        "patient_name": "pooled",
        **episode_summary(episodes),
    }]

    for patient, group in episodes.groupby(
        "patient_name"
    ):

        rows.append({
            "patient_name": patient,
            **episode_summary(group),
        })

    return pd.DataFrame(rows)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True,
    )

    args = parser.parse_args()

    config_path = root / args.config
    spec = load_json(config_path)

    source_audit = audit_sources(spec)

    episodes, unique_validation, training = (
        collect_sources(spec)
    )

    policies, patients = summarise_policies(
        episodes,
        training,
    )

    conditions = summarise_conditions(policies)

    contrasts = paired_effects(
        policies,
        episodes,
    )

    effects = summarise_effects(contrasts)

    factorial = factorial_effects(policies)

    compute = summarise_compute(training)

    nominal = load_nominal(spec)

    unique_policies = policies.loc[
        (policies["scope"] == "validation")
        & (~policies["historical_control"])
    ].copy()

    if len(unique_policies) != 30:
        raise RuntimeError(
            "Incorrect unique policy summary"
        )

    if unique_policies["policy_id"].duplicated().any():
        raise RuntimeError(
            "Duplicate unique policy summary"
        )

    run_id = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")

    output = (
        root
        / spec["output_directory"]
        / run_id
    )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    outputs = {
        "recovery_training_registry.csv": training,
        "recovery_policy_results.csv": unique_policies,
        "recovery_policy_appearances.csv": policies,
        "recovery_condition_summary.csv": conditions,
        "recovery_patient_summary.csv": patients,
        "recovery_paired_contrasts.csv": contrasts,
        "recovery_effect_summary.csv": effects,
        "recovery_factorial_effects.csv": factorial,
        "recovery_compute_summary.csv": compute,
        "recovery_unique_validation_episodes.csv": (
            unique_validation
        ),
        "recovery_nominal_summary.csv": nominal,
    }

    for name, frame in outputs.items():

        frame.to_csv(
            output / name,
            index=False,
        )

    provenance = {
        "experiment_id": spec["experiment_id"],
        "config_sha256": sha256(config_path),
        "analysis_commit": git("rev-parse", "HEAD"),
        "git_status": git("status", "--short"),
        "sources": source_audit,
        "unique_training_runs": len(training),
        "unique_validation_episodes": len(
            unique_validation
        ),
        "total_training_transitions": int(
            training["actual_timesteps"].sum()
        ),
        "total_worker_hours": float(
            training["worker_hours"].sum()
        ),
        "output_sha256": {
            name: sha256(output / name)
            for name in outputs
        },
    }

    save_json(
        output / "recovery_evidence_register.json",
        provenance,
    )

    print("\nUNIQUE TRAINING COMPUTE")
    print(compute.to_string(index=False))

    print(
        "\nTotal transitions:",
        provenance["total_training_transitions"],
    )

    print(
        "Total worker-hours:",
        provenance["total_worker_hours"],
    )

    print("\nVALIDATION CONDITION SUMMARY")

    print(
        conditions.loc[
            conditions["scope"] == "validation",
            [
                "experiment",
                "condition",
                "training_replicates",
                "mean_tir_pct",
                "sd_tir_pct",
                "mean_tbr_70_pct",
                "sd_tbr_70_pct",
                "terminations",
                "passed_mapping_specific",
                "passed_common",
            ],
        ].to_string(index=False)
    )

    print("\nMATCHED INTERVENTION EFFECTS")

    print(
        effects[
            [
                "experiment",
                "control",
                "candidate",
                "paired_seeds",
                "mean_delta_tir_pct",
                "mean_delta_tbr_70_pct",
                "joint_improvement_seeds",
            ]
        ].to_string(index=False)
    )

    print("\nNOMINAL BASAL COMPARATOR")
    print(nominal.to_string(index=False))

    print("\nSaved:", output.relative_to(root))


if __name__ == "__main__":
    main()
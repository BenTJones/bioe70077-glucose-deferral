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


KEYS = ["patient_name", "episode_seed"]

TRAINING_METRICS = {
    "reward": "rollout/ep_rew_mean",
    "explained_variance": "train/explained_variance",
    "approx_kl": "train/approx_kl",
    "clip_fraction": "train/clip_fraction",
    "policy_std": "train/std",
}


def normalise_path(path):

    return str(path).replace("\\", "/")


def verify_hash(path, expected):

    if not path.is_file():
        raise RuntimeError(f"Missing file: {path}")

    actual = sha256(path)

    if actual != expected:
        raise RuntimeError(f"Hash mismatch: {path}")

    return actual


def load_recovery_summary(spec):

    directory = root / spec["recovery_summary"]

    evidence = load_json(
        directory / "recovery_evidence_register.json"
    )

    for name, digest in evidence["output_sha256"].items():

        verify_hash(directory / name, digest)

    registry = pd.read_csv(
        directory / "recovery_training_registry.csv"
    )

    policies = pd.read_csv(
        directory / "recovery_policy_results.csv"
    )

    episodes = pd.read_csv(
        directory / "recovery_unique_validation_episodes.csv"
    )

    if len(registry) != spec["expected_policies"]:
        raise RuntimeError("Incorrect policy count")

    if registry["policy_id"].duplicated().any():
        raise RuntimeError("Duplicate training identities")

    if policies["policy_id"].duplicated().any():
        raise RuntimeError("Duplicate policy results")

    if set(registry["policy_id"]) != set(policies["policy_id"]):
        raise RuntimeError("Policy registry mismatch")

    if episodes.duplicated(["policy_id"] + KEYS).any():
        raise RuntimeError("Duplicate validation episodes")

    return registry, policies, episodes, evidence


def build_evaluation_index(recovery_spec):

    index = {}

    for experiment, relative in recovery_spec["sources"].items():

        directory = root / relative

        provenance = load_json(
            directory / "provenance.json"
        )

        if experiment == "EXP-7B":

            for condition, record in provenance["source_runs"].items():

                policy_id = normalise_path(
                    record["run_directory"]
                )

                index[policy_id] = {
                    "experiment": experiment,
                    "directory": directory,
                    "controller": condition + "_final",
                    "evaluation_type": "patient_generalisation",
                    "steps_sha256": None,
                    "episodes_sha256": None,
                }

            continue

        for record in provenance["sources"]:

            policy_id = normalise_path(
                record["training_run"]
            )

            origin = policy_id.split("/")[2]

            if origin != experiment:
                continue

            if policy_id in index:
                raise RuntimeError(
                    f"Duplicate original evaluation: {policy_id}"
                )

            index[policy_id] = {
                "experiment": experiment,
                "directory": root / record["evaluation_run"],
                "controller": "ppo",
                "evaluation_type": None,
                "steps_sha256": record["steps_sha256"],
                "episodes_sha256": record["episodes_sha256"],
            }

    return index


def load_trajectories(record):

    directory = record["directory"]

    steps_path = directory / "steps.csv"
    episodes_path = directory / "episodes.csv"

    for name, path in [
        ("steps_sha256", steps_path),
        ("episodes_sha256", episodes_path),
    ]:

        expected = record[name]

        if expected is not None:
            verify_hash(path, expected)

    steps = pd.read_csv(steps_path)

    episodes = pd.read_csv(episodes_path)

    scope = record["evaluation_type"]

    if scope is not None:

        steps = steps.loc[
            steps["evaluation_type"] == scope
        ].copy()

        episodes = episodes.loc[
            episodes["evaluation_type"] == scope
        ].copy()

    controller = record["controller"]

    final = steps.loc[
        steps["controller"] == controller
    ].copy()

    reference = steps.loc[
        steps["controller"] == "reference"
    ].copy()

    final_episodes = episodes.loc[
        episodes["controller"] == controller
    ].copy()

    reference_episodes = episodes.loc[
        episodes["controller"] == "reference"
    ].copy()

    evidence = {
        "steps_path": normalise_path(
            steps_path.relative_to(root)
        ),
        "episodes_path": normalise_path(
            episodes_path.relative_to(root)
        ),
        "steps_sha256": sha256(steps_path),
        "episodes_sha256": sha256(episodes_path),
        "historical_hash_verified": (
            record["steps_sha256"] is not None
            and record["episodes_sha256"] is not None
        ),
    }

    return (
        final,
        reference,
        final_episodes,
        reference_episodes,
        evidence,
    )


def validate_trajectory_grid(steps, episodes):

    if episodes.duplicated(KEYS).any():
        raise RuntimeError("Duplicate episode records")

    if steps.duplicated(KEYS + ["decision"]).any():
        raise RuntimeError("Duplicate decision records")

    counts = (
        steps.groupby(KEYS)
        .size()
        .rename("observed")
    )

    expected = episodes.set_index(KEYS)["completed_steps"]

    if set(counts.index) != set(expected.index):
        raise RuntimeError("Trajectory episode mismatch")

    counts = counts.reindex(expected.index)

    mismatched = counts != expected

    if mismatched.any():

        details = pd.DataFrame({
            "observed": counts[mismatched],
            "expected": expected[mismatched],
        })

        raise RuntimeError(
            "Trajectory decision count mismatch:\n"
            + details.to_string()
        )

    for _, group in steps.groupby(KEYS):

        decisions = np.sort(
            group["decision"].to_numpy(dtype=int)
        )

        if len(decisions) > 1:

            np.testing.assert_array_equal(
                np.diff(decisions),
                np.ones(len(decisions) - 1, dtype=int),
            )


def verify_episode_outcomes(actual, expected):

    left = actual.sort_values(KEYS)
    right = expected.sort_values(KEYS)

    if left[KEYS].values.tolist() != right[KEYS].values.tolist():
        raise RuntimeError("Consolidated episode grid mismatch")

    for column in [
        "tir_pct",
        "tbr_70_pct",
        "tbr_54_pct",
        "tar_180_pct",
        "completed_steps",
        "mean_insulin_rate",
        "initial_bg",
    ]:

        np.testing.assert_allclose(
            left[column].to_numpy(dtype=float),
            right[column].to_numpy(dtype=float),
            atol=1e-8,
            rtol=0,
        )

    for column in [
        "gymnasium_seed",
        "patient_component_seed",
        "sensor_component_seed",
        "scenario_component_seed",
        "terminated",
        "truncated",
    ]:

        if left[column].tolist() != right[column].tolist():

            raise RuntimeError(
                f"Episode metadata mismatch: {column}"
            )


def verify_reference_pair(final, reference):

    left = final.sort_values(KEYS)
    right = reference.sort_values(KEYS)

    if left[KEYS].values.tolist() != right[KEYS].values.tolist():
        raise RuntimeError("Reference episode pairing mismatch")

    for column in [
        "gymnasium_seed",
        "patient_component_seed",
        "sensor_component_seed",
        "scenario_component_seed",
    ]:

        if left[column].tolist() != right[column].tolist():

            raise RuntimeError(
                f"Reference seed mismatch: {column}"
            )

    np.testing.assert_allclose(
        left["initial_bg"].to_numpy(dtype=float),
        right["initial_bg"].to_numpy(dtype=float),
        atol=1e-8,
        rtol=0,
    )


def safe_ratio(numerator, denominator):

    if denominator <= 0:
        return np.nan

    return float(numerator / denominator)


def conditional_mean(values, mask):

    count = int(mask.sum())

    if count == 0:
        return np.nan, 0

    return float(values[mask].mean()), count


def action_diagnostics(
    frame,
    low_threshold,
    high_threshold,
):

    ordered = frame.sort_values("decision")

    glucose = ordered["pre_action_cgm"].to_numpy(dtype=float)

    action = ordered["applied_insulin_rate"].to_numpy(dtype=float)

    requested = ordered["requested_basal"].to_numpy(dtype=float)

    if len(action) == 0:
        raise RuntimeError("Empty trajectory")

    if not (
        np.isfinite(glucose).all()
        and np.isfinite(action).all()
        and np.isfinite(requested).all()
    ):

        raise RuntimeError("Non-finite trajectory values")

    if (action < 0).any() or (requested < 0).any():
        raise RuntimeError("Negative insulin delivery")

    mean_action = float(action.mean())

    action_sd = float(action.std(ddof=0))

    glucose_sd = float(glucose.std(ddof=0))

    covariance = float(
        np.mean(
            (glucose - glucose.mean())
            * (action - mean_action)
        )
    )

    correlation = (
        covariance / (glucose_sd * action_sd)
        if glucose_sd > 0 and action_sd > 0
        else np.nan
    )

    slope = (
        covariance / glucose_sd**2
        if glucose_sd > 0
        else np.nan
    )

    low = glucose < low_threshold
    high = glucose > high_threshold

    in_range = (
        (glucose >= low_threshold)
        & (glucose <= high_threshold)
    )

    low_mean, low_count = conditional_mean(action, low)

    high_mean, high_count = conditional_mean(action, high)

    range_mean, range_count = conditional_mean(action, in_range)

    changes = np.abs(np.diff(action))

    return {
        "decisions": len(action),
        "mean_action": mean_action,
        "action_sd": action_sd,
        "action_cv_pct": 100.0 * safe_ratio(
            action_sd,
            mean_action,
        ),
        "action_min": float(action.min()),
        "action_max": float(action.max()),
        "action_q05": float(np.quantile(action, 0.05)),
        "action_q95": float(np.quantile(action, 0.95)),
        "action_mean_abs_change": (
            float(changes.mean())
            if len(changes)
            else np.nan
        ),
        "cgm_action_correlation": correlation,
        "cgm_action_slope": slope,
        "action_change_per_100_mgdl": 100.0 * slope,
        "low_cgm_decisions": low_count,
        "high_cgm_decisions": high_count,
        "in_range_cgm_decisions": range_count,
        "low_cgm_mean_action": low_mean,
        "high_cgm_mean_action": high_mean,
        "in_range_cgm_mean_action": range_mean,
        "high_minus_low_action": high_mean - low_mean,
        "requested_min": float(requested.min()),
        "requested_max": float(requested.max()),
    }


def action_bounds(environment, patient, requested):

    mode = environment.get(
        "learned_action_mode",
        "absolute",
    )

    if mode == "absolute":

        lower = float(
            environment.get("learned_action_min", 0.0)
        )

        upper = float(
            environment["learned_action_max"]
        )

        return lower, upper

    if mode == "patient_relative":

        # Do not infer the configured cap from observed actions.
        return None

    raise RuntimeError(f"Unknown action mode: {mode}")


def boundary_diagnostics(requested, bounds, fraction):

    requested = np.asarray(requested, dtype=float)

    if bounds is None:

        return {
            "action_lower_bound": np.nan,
            "action_upper_bound": np.nan,
            "near_lower_pct": np.nan,
            "near_upper_pct": np.nan,
            "exact_lower_pct": np.nan,
            "exact_upper_pct": np.nan,
        }

    lower, upper = bounds

    if upper <= lower:
        raise RuntimeError("Invalid action bounds")

    if (
        (requested < lower - 1e-8).any()
        or (requested > upper + 1e-8).any()
    ):

        raise RuntimeError("Requested action outside bounds")

    width = upper - lower

    return {
        "action_lower_bound": lower,
        "action_upper_bound": upper,
        "near_lower_pct": 100.0 * np.mean(
            requested <= lower + fraction * width
        ),
        "near_upper_pct": 100.0 * np.mean(
            requested >= upper - fraction * width
        ),
        "exact_lower_pct": 100.0 * np.mean(
            np.isclose(requested, lower, atol=1e-8, rtol=0)
        ),
        "exact_upper_pct": 100.0 * np.mean(
            np.isclose(requested, upper, atol=1e-8, rtol=0)
        ),
    }


def analyse_policy(
    policy,
    expected_episodes,
    evaluation,
    spec,
):

    (
        final,
        reference,
        final_episodes,
        reference_episodes,
        evidence,
    ) = load_trajectories(evaluation)

    validate_trajectory_grid(final, final_episodes)

    validate_trajectory_grid(reference, reference_episodes)

    verify_episode_outcomes(
        final_episodes,
        expected_episodes,
    )

    verify_reference_pair(
        final_episodes,
        reference_episodes,
    )

    directory = root / policy["policy_id"]

    environment = load_json(
        directory / "environment_config.json"
    )

    identity = {
        "policy_id": policy["policy_id"],
        "experiment": policy["experiment"],
        "condition": policy["condition"],
        "training_seed": int(policy["training_seed"]),
    }

    episode_index = final_episodes.set_index(KEYS)

    reference_groups = reference.groupby(KEYS)

    rows = []

    for key, frame in final.groupby(KEYS):

        patient, seed = key

        diagnostic = action_diagnostics(
            frame,
            spec["low_cgm_threshold"],
            spec["high_cgm_threshold"],
        )

        comparator = action_diagnostics(
            reference_groups.get_group(key),
            spec["low_cgm_threshold"],
            spec["high_cgm_threshold"],
        )

        bounds = action_bounds(
            environment,
            patient,
            frame["requested_basal"],
        )

        boundary = boundary_diagnostics(
            frame["requested_basal"],
            bounds,
            spec["boundary_fraction"],
        )

        outcome = episode_index.loc[key]

        rows.append({
            **identity,
            "patient_name": patient,
            "episode_seed": int(seed),
            **diagnostic,
            **boundary,
            "reference_mean_action": comparator["mean_action"],
            "reference_action_cv_pct": comparator["action_cv_pct"],
            "reference_decisions": comparator["decisions"],
            "ppo_reference_rate_ratio": safe_ratio(
                diagnostic["mean_action"],
                comparator["mean_action"],
            ),
            "ppo_reference_rate_difference": (
                diagnostic["mean_action"]
                - comparator["mean_action"]
            ),
            "tir_pct": float(outcome["tir_pct"]),
            "tbr_70_pct": float(outcome["tbr_70_pct"]),
            "tbr_54_pct": float(outcome["tbr_54_pct"]),
            "tar_180_pct": float(outcome["tar_180_pct"]),
            "completion_pct": float(outcome["completion_pct"]),
            "terminated": bool(outcome["terminated"]),
        })

    evidence["policy_id"] = policy["policy_id"]

    return pd.DataFrame(rows), evidence


def analyse_learning(policy, spec):

    directory = root / policy["policy_id"]

    if policy["experiment"] == "EXP-7B":

        filenames = {
            "R0": "r0_progress.csv",
            "R1": "r1_progress.csv",
        }

        condition = policy["condition"]

        if condition not in filenames:
            raise RuntimeError(
                f"Unknown EXP-7B condition: {condition}"
            )

        progress_path = (
            directory / "logs" / filenames[condition]
        )

    else:

        progress_path = (
            directory / "logs" / "progress.csv"
        )

    monitor_path = directory / "training.monitor.csv"

    for path in [progress_path, monitor_path]:

        if not path.is_file():
            raise RuntimeError(
                f"Missing training log: {path}"
            )


    progress = pd.read_csv(progress_path)

    monitor = pd.read_csv(
        monitor_path,
        skiprows=1,
    )

    config = load_json(
        directory / "experiment_config.json"
    )

    n_steps = int(config["training"]["ppo"]["n_steps"])

    transitions = int(policy["actual_timesteps"])

    expected = np.arange(
        n_steps,
        transitions + 1,
        n_steps,
    )

    np.testing.assert_array_equal(
        progress["time/total_timesteps"].to_numpy(dtype=int),
        expected,
    )

    lengths = monitor["l"].to_numpy(dtype=int)

    horizon = spec["expected_horizon"]

    if ((lengths <= 0) | (lengths > horizon)).any():
        raise RuntimeError("Invalid training episode lengths")

    window = spec["learning_window"]

    identity = {
        "policy_id": policy["policy_id"],
        "experiment": policy["experiment"],
        "condition": policy["condition"],
        "training_seed": int(policy["training_seed"]),
    }

    row = {
        **identity,
        "transitions": transitions,
        "rollout_iterations": len(progress),
        "training_episodes": len(monitor),
        "short_training_episodes": int(
            (lengths < horizon).sum()
        ),
        "short_training_episode_pct": 100.0 * np.mean(
            lengths < horizon
        ),
        "mean_training_episode_length": float(
            lengths.mean()
        ),
    }

    for label, column in TRAINING_METRICS.items():

        values = progress[column].to_numpy(dtype=float)

        first = values[:window]
        last = values[-window:]

        if not (
            np.isfinite(first).any()
            and np.isfinite(last).any()
        ):

            raise RuntimeError(
                f"Missing learning diagnostic: {column}"
            )

        row[f"first20_{label}"] = float(np.nanmean(first))

        row[f"last20_{label}"] = float(np.nanmean(last))

        row[f"delta_{label}"] = (
            row[f"last20_{label}"]
            - row[f"first20_{label}"]
        )

    row["policy_std_final_initial_ratio"] = safe_ratio(
        row["last20_policy_std"],
        row["first20_policy_std"],
    )

    for key, value in identity.items():

        progress[key] = value
        monitor[key] = value

    evidence = {
        "policy_id": policy["policy_id"],
        "progress_path": normalise_path(
            progress_path.relative_to(root)
        ),
        "monitor_path": normalise_path(
            monitor_path.relative_to(root)
        ),
        "progress_sha256": sha256(progress_path),
        "monitor_sha256": sha256(monitor_path),
    }

    return row, progress, monitor, evidence


ACTION_METRICS = [
    "mean_action",
    "action_sd",
    "action_cv_pct",
    "action_mean_abs_change",
    "cgm_action_correlation",
    "cgm_action_slope",
    "action_change_per_100_mgdl",
    "low_cgm_mean_action",
    "high_cgm_mean_action",
    "high_minus_low_action",
    "reference_mean_action",
    "ppo_reference_rate_ratio",
    "ppo_reference_rate_difference",
    "near_lower_pct",
    "near_upper_pct",
    "exact_lower_pct",
    "exact_upper_pct",
    "tir_pct",
    "tbr_70_pct",
    "tar_180_pct",
    "completion_pct",
]


def aggregate_diagnostics(episodes, keys):

    rows = []

    for key, group in episodes.groupby(keys):

        if not isinstance(key, tuple):
            key = (key,)

        row = dict(zip(keys, key))

        row["episodes"] = len(group)

        row["decisions"] = int(
            group["decisions"].sum()
        )

        row["terminations"] = int(
            group["terminated"].sum()
        )

        row["low_cgm_decisions"] = int(
            group["low_cgm_decisions"].sum()
        )

        row["high_cgm_decisions"] = int(
            group["high_cgm_decisions"].sum()
        )

        row["episodes_with_both_states"] = int(
            group["high_minus_low_action"].notna().sum()
        )

        for metric in ACTION_METRICS:

            row[metric] = float(
                group[metric].mean()
            )

            row[f"{metric}_valid_episodes"] = int(
                group[metric].notna().sum()
            )

        rows.append(row)

    return pd.DataFrame(rows)


def summarise_conditions(policy_summary):

    rows = []

    for key, group in policy_summary.groupby(
        ["experiment", "condition", "patient_name"]
    ):

        experiment, condition, patient = key

        row = {
            "experiment": experiment,
            "condition": condition,
            "patient_name": patient,
            "training_replicates": len(group),
            "terminations": int(
                group["terminations"].sum()
            ),
        }

        for metric in ACTION_METRICS:

            row[f"mean_{metric}"] = float(
                group[metric].mean()
            )

            row[f"sd_{metric}"] = float(
                group[metric].std(ddof=1)
            )

            row[f"valid_seeds_{metric}"] = int(
                group[metric].notna().sum()
            )

        rows.append(row)

    return pd.DataFrame(rows)


def patient_contrasts(patient_summary):

    rows = []

    for policy_id, group in patient_summary.groupby(
        "policy_id"
    ):

        indexed = group.set_index("patient_name")

        if set(indexed.index) != {
            "adult#004",
            "adult#005",
        }:

            raise RuntimeError("Unexpected validation patients")

        a = indexed.loc["adult#004"]
        b = indexed.loc["adult#005"]

        rows.append({
            "policy_id": policy_id,
            "experiment": a["experiment"],
            "condition": a["condition"],
            "training_seed": int(a["training_seed"]),
            "patient004_mean_action": a["mean_action"],
            "patient005_mean_action": b["mean_action"],
            "ppo_patient005_004_ratio": safe_ratio(
                b["mean_action"],
                a["mean_action"],
            ),
            "reference_patient005_004_ratio": safe_ratio(
                b["reference_mean_action"],
                a["reference_mean_action"],
            ),
            "patient004_tbr70_pct": a["tbr_70_pct"],
            "patient005_tbr70_pct": b["tbr_70_pct"],
            "patient005_minus004_tir": (
                b["tir_pct"] - a["tir_pct"]
            ),
        })

    return pd.DataFrame(rows)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--config", required=True)

    args = parser.parse_args()

    config_path = root / args.config

    spec = load_json(config_path)

    recovery_spec = load_json(
        root / spec["recovery_config"]
    )

    registry, policies, expected, source_evidence = (
        load_recovery_summary(spec)
    )

    evaluation_index = build_evaluation_index(
        recovery_spec
    )

    if set(evaluation_index) != set(registry["policy_id"]):
        raise RuntimeError("Original evaluation register mismatch")

    episode_frames = []
    learning_rows = []
    progress_frames = []
    monitor_frames = []
    trajectory_evidence = []
    learning_evidence = []

    for policy in policies.to_dict("records"):

        policy_id = policy["policy_id"]

        expected_episodes = expected.loc[
            expected["policy_id"] == policy_id
        ]

        print("Analysing:", policy_id)

        diagnostics, evidence = analyse_policy(
            policy,
            expected_episodes,
            evaluation_index[policy_id],
            spec,
        )

        episode_frames.append(diagnostics)

        trajectory_evidence.append(evidence)

        row, progress, monitor, evidence = analyse_learning(
            policy,
            spec,
        )

        learning_rows.append(row)
        progress_frames.append(progress)
        monitor_frames.append(monitor)
        learning_evidence.append(evidence)

    episodes = pd.concat(
        episode_frames,
        ignore_index=True,
    )

    if len(episodes) != 600:
        raise RuntimeError("Incorrect final episode count")

    if episodes.duplicated(["policy_id"] + KEYS).any():
        raise RuntimeError("Duplicate diagnostic episodes")

    identity = [
        "policy_id",
        "experiment",
        "condition",
        "training_seed",
    ]

    patient_summary = aggregate_diagnostics(
        episodes,
        identity + ["patient_name"],
    )

    policy_summary = aggregate_diagnostics(
        episodes,
        identity,
    )

    condition_summary = summarise_conditions(
        patient_summary
    )

    contrasts = patient_contrasts(
        patient_summary
    )

    learning = pd.DataFrame(learning_rows)

    progress = pd.concat(
        progress_frames,
        ignore_index=True,
    )

    monitor = pd.concat(
        monitor_frames,
        ignore_index=True,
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
        "episode_action_diagnostics.csv": episodes,
        "patient_action_summary.csv": patient_summary,
        "policy_action_summary.csv": policy_summary,
        "condition_action_summary.csv": condition_summary,
        "patient_dosing_contrasts.csv": contrasts,
        "learning_summary.csv": learning,
        "training_progress.csv": progress,
        "training_episodes.csv": monitor,
    }

    for name, frame in outputs.items():

        frame.to_csv(
            output / name,
            index=False,
        )

    provenance = {
        "experiment_id": spec["experiment_id"],
        "config_sha256": sha256(config_path),
        "analysis_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
        ).strip(),
        "recovery_evidence_sha256": sha256(
            root
            / spec["recovery_summary"]
            / "recovery_evidence_register.json"
        ),
        "recovery_analysis_commit": (
            source_evidence["analysis_commit"]
        ),
        "trajectory_sources": trajectory_evidence,
        "learning_sources": learning_evidence,
        "unique_policies": len(policy_summary),
        "validation_episodes": len(episodes),
        "validation_decisions": int(
            episodes["decisions"].sum()
        ),
        "output_sha256": {
            name: sha256(output / name)
            for name in outputs
        },
    }

    save_json(
        output / "provenance.json",
        provenance,
    )

    print("\nPATIENT ACTION SUMMARY")

    print(
        patient_summary[
            [
                "experiment",
                "condition",
                "training_seed",
                "patient_name",
                "mean_action",
                "action_cv_pct",
                "cgm_action_correlation",
                "action_change_per_100_mgdl",
                "ppo_reference_rate_ratio",
                "tbr_70_pct",
            ]
        ].to_string(index=False)
    )

    print("\nLEARNING SUMMARY")

    print(
        learning[
            [
                "experiment",
                "condition",
                "training_seed",
                "first20_reward",
                "last20_reward",
                "first20_policy_std",
                "last20_policy_std",
                "short_training_episodes",
            ]
        ].to_string(index=False)
    )

    print("\nUnique policies:", len(policy_summary))

    print("Validation episodes:", len(episodes))

    print("Validation decisions:", episodes["decisions"].sum())

    print("Saved:", output.relative_to(root))


if __name__ == "__main__":
    main()
import argparse
import subprocess
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from scripts.train_glucose import (
    root,
    load_json,
    save_json,
    load_experiment,
    sha256,
)

from scripts.prep_recovery_long_budget import build_configs

from scripts.eval_recovery_population import (
    completed_run,
    assess_policy,
)

from scripts.analyse_recovery_gae import (
    SHARED_PATHS,
    verify_shared_code,
    read_evaluation,
    verify_pair,
)


PREFLIGHT = (
    root / "results/processed/EXP-7H/preflight"
    / "configuration_audit.json"
)

TRAINING_COMMIT = "fa8737a"

RUNTIME_KEYS = (
    "python_version",
    "packages",
    "torch_version",
    "torch_threads",
    "execution_device",
)


def git(*args):

    return subprocess.check_output(
        ["git", *args],
        cwd=root,
        text=True,
    ).strip()


def audit_run(path, expected, budget):

    config, env, env_path = load_experiment(path)

    if config != expected:
        raise RuntimeError("Unexpected configuration")

    run = completed_run(root / config["output_directory"])

    summary = load_json(run / "summary.json")
    provenance = load_json(run / "provenance.json")

    if summary["seed"] != config["training"]["seed"]:
        raise RuntimeError("Training seed mismatch")

    for key in ("requested_timesteps", "actual_timesteps"):

        if summary[key] != budget:
            raise RuntimeError(f"Budget mismatch: {key}")

    if load_json(run / "experiment_config.json") != config:
        raise RuntimeError("Saved configuration mismatch")

    if load_json(run / "environment_config.json") != env:
        raise RuntimeError("Saved environment mismatch")

    hashes = {
        "config_sha256": sha256(path),
        "base_environment_sha256": sha256(env_path),
        "patient_manifest_sha256": sha256(
            root / env["patient_manifest"]
        ),
        "scenario_manifest_sha256": sha256(
            root / env["scenario_manifest"]
        ),
    }

    for key, value in hashes.items():

        if provenance[key] != value:
            raise RuntimeError(f"Provenance mismatch: {key}")

    return {
        "architecture": "LSTM",
        "seed": summary["seed"],
        "run": run,
        "config": config,
        "training_commit": provenance["git_commit"],
        "actual_timesteps": summary["actual_timesteps"],
        "runtime_seconds": summary["training_runtime_seconds"],
        "steps_per_second": summary["training_steps_per_second"],
        "checkpoint_sha256": sha256(run / "final_model.zip"),
        "initial_checkpoint_sha256": sha256(
            run / "initial_model.zip"
        ),
    }


def audit(spec, spec_path):

    candidates, historical = build_configs(spec)

    frozen = load_json(PREFLIGHT)

    if frozen["specification_sha256"] != sha256(spec_path):
        raise RuntimeError("Specification changed after freeze")

    if frozen["historical_controls"] != historical:
        raise RuntimeError("Historical control evidence changed")

    if git("status", "--porcelain", "--", *SHARED_PATHS):
        raise RuntimeError("Dirty shared implementation")

    verify_shared_code(TRAINING_COMMIT, "HEAD")

    records = []
    source_diffs = {}

    for name, expected in candidates.items():

        path = root / spec["config_directory"] / f"{name}.json"

        if sha256(path) != frozen["candidate_config_sha256"][name]:
            raise RuntimeError("Candidate configuration changed")

        old_path = root / historical[name]["source_config"]

        old = audit_run(
            old_path,
            load_json(old_path),
            251904,
        )

        new = audit_run(path, expected, 2015232)

        if new["training_commit"] != git(
            "rev-parse", TRAINING_COMMIT
        ):
            raise RuntimeError("Unexpected training revision")

        if old["seed"] != new["seed"]:
            raise RuntimeError("Unmatched training seeds")

        if old["checkpoint_sha256"] != historical[name][
            "source_checkpoint_sha256"
        ]:
            raise RuntimeError("Historical checkpoint changed")

        old_env = load_json(old["run"] / "environment_config.json")
        new_env = load_json(new["run"] / "environment_config.json")

        if old_env != new_env:
            raise RuntimeError("Different environments")

        old_prov = load_json(old["run"] / "provenance.json")
        new_prov = load_json(new["run"] / "provenance.json")

        for key in RUNTIME_KEYS:

            if old_prov[key] != new_prov[key]:
                raise RuntimeError(f"Runtime mismatch: {key}")

        old_initial = load_json(old["run"] / "initial_policy.json")
        new_initial = load_json(new["run"] / "initial_policy.json")

        np.testing.assert_allclose(
            old_initial["actor_output_bias"],
            new_initial["actor_output_bias"],
            rtol=0,
            atol=1e-7,
        )

        source_diffs[str(new["seed"])] = git(
            "diff",
            old["training_commit"],
            new["training_commit"],
            "--",
            *SHARED_PATHS,
        )

        old["condition"] = "short"
        new["condition"] = "long"

        records.extend([old, new])

        print(
            "Verified:",
            new["seed"],
            new["run"].name,
            new["actual_timesteps"],
            f"{new['runtime_seconds']:.2f} seconds",
        )

    if len(records) != 6:
        raise RuntimeError("Incomplete matched design")

    source_spec = load_json(root / spec["source_spec"])

    source = load_json(root / source_spec["source_spec"])

    patients = ["adult#004", "adult#005"]

    return records, patients, source, source_diffs


def horizon_bounds(episodes):

    steps = episodes["completed_steps"].to_numpy(dtype=float)

    if (steps <= 0).any() or (steps > 480).any():
        raise RuntimeError("Invalid episode length")

    fraction = steps / 480

    result = episodes.copy()

    for metric in ("tir_pct", "tbr_70_pct", "tbr_54_pct"):

        result[f"{metric}_lower"] = (
            fraction * result[metric]
        )

        result[f"{metric}_upper"] = (
            fraction * result[metric]
            + 100 * (1 - fraction)
        )

    return result


def learning_diagnostics(record):

    run = record["run"]

    paths = list(run.rglob("progress.csv"))

    if len(paths) != 1:
        raise RuntimeError("Ambiguous training progress file")

    progress = pd.read_csv(paths[0])

    expected_rows = record["actual_timesteps"] // 2048

    if len(progress) != expected_rows:
        raise RuntimeError("Unexpected training progress length")

    expected_steps = np.arange(
        2048,
        record["actual_timesteps"] + 1,
        2048,
    )

    np.testing.assert_array_equal(
        progress["time/total_timesteps"].to_numpy(),
        expected_steps,
    )

    monitor_path = run / "training.monitor.csv"

    monitor = pd.read_csv(monitor_path, skiprows=1)

    if monitor.empty:
        raise RuntimeError("Missing training episodes")

    if (monitor["l"] <= 0).any() or (monitor["l"] > 480).any():
        raise RuntimeError("Invalid training episode length")

    short = monitor["l"] < 480

    row = {
        "condition": record["condition"],
        "training_seed": record["seed"],
        "transitions": record["actual_timesteps"],
        "runtime_seconds": record["runtime_seconds"],
        "completed_training_episodes": len(monitor),
        "short_training_episodes": int(short.sum()),
        "short_training_episode_pct": float(100 * short.mean()),
        "mean_training_episode_length": float(monitor["l"].mean()),
    }

    columns = {
        "rollout/ep_rew_mean": "reward",
        "train/explained_variance": "explained_variance",
        "train/approx_kl": "approx_kl",
        "train/clip_fraction": "clip_fraction",
        "train/std": "policy_std",
    }

    for column, name in columns.items():

        if column not in progress:
            raise RuntimeError(f"Missing training metric: {column}")

        values = progress[column].dropna()

        row[f"first20_{name}"] = float(values.head(20).mean())
        row[f"last20_{name}"] = float(values.tail(20).mean())

    progress = progress.assign(
        condition=record["condition"],
        training_seed=record["seed"],
    )

    monitor = monitor.assign(
        condition=record["condition"],
        training_seed=record["seed"],
    )

    evidence = {
        "progress_sha256": sha256(paths[0]),
        "monitor_sha256": sha256(monitor_path),
    }

    return row, progress, monitor, evidence


def paired_contrasts(policies):

    metrics = [
        "mean_tir_pct",
        "mean_tbr70_pct",
        "mean_tbr54_pct",
        "terminations",
        "mean_completion_pct",
    ]

    rows = []

    for seed, group in policies.groupby("training_seed"):

        if len(group) != 2 or set(group["condition"]) != {
            "short", "long"
        }:
            raise RuntimeError("Incomplete policy pair")

        pair = group.set_index("condition")

        row = {"training_seed": seed}

        for metric in metrics:

            old = float(pair.loc["short", metric])
            new = float(pair.loc["long", metric])

            row[f"short_{metric}"] = old
            row[f"long_{metric}"] = new
            row[f"delta_{metric}"] = new - old

        rows.append(row)

    return pd.DataFrame(rows)


def competence_decision(policies):

    final = policies[policies["condition"] == "long"]

    if sorted(final["training_seed"].tolist()) != [
        7201, 7202, 7203
    ]:
        raise RuntimeError("Incomplete competence assessment")

    passed = final["passed"] & final["passed_common"]

    return {
        "advance": bool(passed.all()),
        "passed_policies": int(passed.sum()),
        "required_policies": 3,
        "passed_seeds": final.loc[
            passed, "training_seed"
        ].astype(int).tolist(),
    }


def summarise(spec, spec_path, records, patients, source, diffs):

    policy_rows = []
    episode_frames = []
    action_frames = []
    learning_rows = []
    progress_frames = []
    monitor_frames = []
    evidence = []

    historical = {}
    common_random = {}

    for record in records:

        seed = record["seed"]
        condition = record["condition"]

        episodes, actions, provenance = read_evaluation(
            record, patients, source
        )

        metrics = episodes[
            ["tir_pct", "tbr_70_pct", "tbr_54_pct", "completion_pct"]
        ].to_numpy(dtype=float)

        if (
            not np.isfinite(metrics).all()
            or (metrics < 0).any()
            or (metrics > 100).any()
        ):
            raise RuntimeError("Invalid episode metrics")

        if condition == "short":

            historical[seed] = episodes.copy()

            # Original affine LSTM random comparator.
            base_config = load_json(
                root / source["base_configs"]["LSTM"]
            )

            base_spec = load_json(root / spec["source_spec"])

            population_dir = root / source["config_directory"]

            common_path = population_dir / f"LSTM_{seed}.json"

            common_record = audit_run(
                common_path,
                load_json(common_path),
                251904,
            )

            common_episodes, _, common_evidence = read_evaluation(
                common_record, patients, source
            )

            verify_pair(common_episodes, episodes)

            common_random[seed] = float(
                common_episodes.loc[
                    common_episodes["controller"] == "random",
                    "tir_pct",
                ].mean()
            )

            evidence.append({
                "condition": "common_random_source",
                **common_evidence,
            })

        else:

            verify_pair(historical[seed], episodes)

        result = assess_policy(
            episodes, source["competence"]
        )

        common_improvement = (
            result["mean_tir_pct"] > result["initial_mean_tir_pct"]
            and result["mean_tir_pct"] > common_random[seed]
        )

        physiological_checks = all(
            result[key]
            for key in (
                "pass_tir",
                "pass_pooled_tbr",
                "pass_patient_tbr",
                "pass_terminations",
                "pass_completion",
            )
        )

        policy_rows.append({
            "condition": condition,
            "training_seed": seed,
            **result,
            "common_random_tir": common_random[seed],
            "pass_common_improvement": common_improvement,
            "passed_common": (
                physiological_checks and common_improvement
            ),
        })

        episodes = horizon_bounds(episodes)

        episode_frames.append(
            episodes.assign(
                condition=condition,
                training_seed=seed,
            )
        )

        action_frames.append(
            actions.assign(
                condition=condition,
                training_seed=seed,
            )
        )

        learning, progress, monitor, training_evidence = (
            learning_diagnostics(record)
        )

        learning_rows.append(learning)
        progress_frames.append(progress)
        monitor_frames.append(monitor)

        evidence.append({
            "condition": condition,
            **provenance,
            **training_evidence,
        })

    policies = pd.DataFrame(policy_rows)

    paired = paired_contrasts(policies)

    episodes = pd.concat(episode_frames, ignore_index=True)
    actions = pd.concat(action_frames, ignore_index=True)

    final = episodes[episodes["controller"] == "ppo"]

    patient_summary = final.groupby(
        ["condition", "training_seed", "patient_name"],
        as_index=False,
    ).agg(
        mean_tir_pct=("tir_pct", "mean"),
        mean_tbr70_pct=("tbr_70_pct", "mean"),
        mean_tbr54_pct=("tbr_54_pct", "mean"),
        terminations=("terminated", "sum"),
        mean_completion_pct=("completion_pct", "mean"),
        mean_insulin_rate=("mean_insulin_rate", "mean"),
        tir_lower=("tir_pct_lower", "mean"),
        tir_upper=("tir_pct_upper", "mean"),
        tbr70_lower=("tbr_70_pct_lower", "mean"),
        tbr70_upper=("tbr_70_pct_upper", "mean"),
    )

    action_summary = actions.groupby(
        ["condition", "training_seed", "patient_name"],
        as_index=False,
    ).mean(numeric_only=True).drop(columns=["episode_seed"])

    condition_summary = policies.groupby(
        "condition", as_index=False
    ).agg(
        policies=("training_seed", "size"),
        passed_original=("passed", "sum"),
        passed_common=("passed_common", "sum"),
        mean_tir_pct=("mean_tir_pct", "mean"),
        sd_tir_pct=("mean_tir_pct", "std"),
        mean_tbr70_pct=("mean_tbr70_pct", "mean"),
        sd_tbr70_pct=("mean_tbr70_pct", "std"),
        mean_tbr54_pct=("mean_tbr54_pct", "mean"),
        terminations=("terminations", "sum"),
        mean_completion_pct=("mean_completion_pct", "mean"),
    )

    decision = competence_decision(policies)

    decision["mean_delta_tir"] = float(
        paired["delta_mean_tir_pct"].mean()
    )

    decision["mean_delta_tbr70"] = float(
        paired["delta_mean_tbr70_pct"].mean()
    )

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    output = (
        root / "results/processed/EXP-7H"
        / "budget_comparison" / run_id
    )

    output.mkdir(parents=True, exist_ok=False)

    outputs = {
        "policy_competence.csv": policies,
        "paired_contrasts.csv": paired,
        "condition_summary.csv": condition_summary,
        "patient_summary.csv": patient_summary,
        "episodes.csv": episodes,
        "action_statistics.csv": actions,
        "action_summary.csv": action_summary,
        "learning_summary.csv": pd.DataFrame(learning_rows),
        "training_progress.csv": pd.concat(
            progress_frames, ignore_index=True
        ),
        "training_episodes.csv": pd.concat(
            monitor_frames, ignore_index=True
        ),
    }

    for name, frame in outputs.items():
        frame.to_csv(output / name, index=False)

    save_json(output / "decision.json", decision)
    save_json(output / "source_differences.json", diffs)

    save_json(
        output / "provenance.json",
        {
            "config_sha256": sha256(spec_path),
            "preflight_sha256": sha256(PREFLIGHT),
            "analysis_commit": git("rev-parse", "HEAD"),
            "sources": evidence,
            "output_sha256": {
                name: sha256(output / name)
                for name in [
                    *outputs,
                    "decision.json",
                    "source_differences.json",
                ]
            },
        },
    )

    print("\nCONDITION SUMMARY")
    print(condition_summary.to_string(index=False))

    print("\nPOLICY COMPETENCE")
    print(policies.to_string(index=False))

    print("\nPAIRED CONTRASTS")
    print(paired.to_string(index=False))

    print("\nPATIENT SUMMARY")
    print(patient_summary.to_string(index=False))

    print("\nACTION SUMMARY")
    print(action_summary.to_string(index=False))

    print("\nLEARNING SUMMARY")
    print(pd.DataFrame(learning_rows).to_string(index=False))

    print("\nADVANCEMENT DECISION")
    print(decision)

    print("\nSaved:", output.relative_to(root))


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)

    parser.add_argument(
        "--stage",
        choices=["audit", "summarise"],
        required=True,
    )

    args = parser.parse_args()

    path = root / args.config
    spec = load_json(path)

    records, patients, source, diffs = audit(spec, path)

    if args.stage == "summarise":

        summarise(
            spec, path, records, patients, source, diffs
        )


if __name__ == "__main__":
    main()
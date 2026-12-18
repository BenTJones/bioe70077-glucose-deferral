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
from scripts.prep_recovery_action_space import build_configs
from scripts.eval_recovery_population import (
    audit_training,
    completed_run,
    evaluate,
    assess_policy,
)
from scripts.analyse_recovery_gae import (
    SHARED_PATHS,
    verify_shared_code,
    read_evaluation,
    verify_pair,
)

PREFLIGHT = (
    root / "results/processed/EXP-7F/preflight"
    / "20261217T234320078182Z"
)

IMPLEMENTATION_COMMIT = "446c270"


def audit(spec, spec_path):

    source = load_json(root / spec["source_spec"])

    preflight = load_json(PREFLIGHT / "provenance.json")

    if not load_json(PREFLIGHT / "decision.json")["passed"]:
        raise RuntimeError("Preflight did not pass")

    if preflight["specification_sha256"] != sha256(spec_path):
        raise RuntimeError("Specification changed since preflight")

    for name, expected in preflight["output_sha256"].items():
        if sha256(PREFLIGHT / name) != expected:
            raise RuntimeError("Preflight output changed")

    verify_shared_code(IMPLEMENTATION_COMMIT, "HEAD")

    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--", *SHARED_PATHS],
        cwd=root,
        text=True,
    ).strip()

    if dirty:
        raise RuntimeError("Uncommitted shared implementation changes")

    controls, patients = audit_training(source)

    controls = {
        record["seed"]: record
        for record in controls
        if record["architecture"] == "LSTM"
    }

    records = []

    for seed in spec["training_seeds"]:

        record = dict(controls[seed])
        record["condition"] = "F0"

        records.append(record)

    for name, expected in build_configs(spec).items():

        path = root / spec["config_directory"] / f"{name}.json"

        config, env_config, env_path = load_experiment(path)

        if config != expected:
            raise RuntimeError(f"Unexpected config: {name}")

        if preflight["source_configs"][name]["config_sha256"] != sha256(path):
            raise RuntimeError(f"Config differs from preflight: {name}")

        run = completed_run(root / config["output_directory"])

        summary = load_json(run / "summary.json")
        provenance = load_json(run / "provenance.json")

        seed = config["training"]["seed"]

        if summary["seed"] != seed:
            raise RuntimeError("Incorrect training seed")

        if summary["actual_timesteps"] != spec_budget(config):
            raise RuntimeError("Incorrect training budget")

        if load_json(run / "experiment_config.json") != config:
            raise RuntimeError("Saved config mismatch")

        if load_json(run / "environment_config.json") != env_config:
            raise RuntimeError("Saved environment mismatch")

        hashes = {
            "config_sha256": sha256(path),
            "base_environment_sha256": sha256(env_path),
            "patient_manifest_sha256": sha256(
                root / env_config["patient_manifest"]
            ),
            "scenario_manifest_sha256": sha256(
                root / env_config["scenario_manifest"]
            ),
        }

        for key, value in hashes.items():
            if provenance[key] != value:
                raise RuntimeError(f"{name}: {key} mismatch")

        verify_shared_code(
            IMPLEMENTATION_COMMIT,
            provenance["git_commit"],
        )

        old_provenance = load_json(
            controls[seed]["run"] / "provenance.json"
        )

        for key in (
            "python_version",
            "packages",
            "torch_version",
            "torch_threads",
            "execution_device",
        ):
            if provenance[key] != old_provenance[key]:
                raise RuntimeError(f"Runtime mismatch: {key}")

        initial = load_json(run / "initial_policy.json")

        np.testing.assert_allclose(
            initial["actor_output_bias"],
            preflight["source_configs"][name]["actor_output_bias"],
            rtol=0,
            atol=1e-7,
        )

        records.append({
            "condition": name.split("_")[0],
            "architecture": "LSTM",
            "seed": seed,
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
        })

    new = [r for r in records if r["condition"] != "F0"]

    if len(new) != 9 or len(records) != 12:
        raise RuntimeError("Incomplete factorial design")

    if len({r["training_commit"] for r in new}) != 1:
        raise RuntimeError("Different new training revisions")

    print("\nEXP-7F TRAINING AUDIT")

    for record in new:

        print(
            record["condition"],
            record["seed"],
            record["run"].name,
            record["actual_timesteps"],
            f"{record['runtime_seconds']:.2f} seconds",
            f"{record['steps_per_second']:.2f} steps/s",
        )

    print("New policies:", len(new))
    print("New transitions:", sum(r["actual_timesteps"] for r in new))

    print(
        "Aggregate worker-hours:",
        sum(r["runtime_seconds"] for r in new) / 3600,
    )

    return records, patients, source


def spec_budget(config):

    budget = config["training"]["total_timesteps"]

    if budget != 251904:
        raise RuntimeError("Unexpected configured budget")

    return budget


def factorial_effects(policies):

    metrics = [
        "mean_tir_pct",
        "mean_tbr70_pct",
        "mean_tbr54_pct",
        "terminations",
        "mean_completion_pct",
    ]

    rows = []

    for metric in metrics:

        pivot = policies.pivot(
            index="training_seed",
            columns="condition",
            values=metric,
        )

        if set(pivot.columns) != {"F0", "F1", "F2", "F3"}:
            raise RuntimeError("Incomplete factorial conditions")

        if pivot.isna().any().any():
            raise RuntimeError("Missing factorial value")

        for seed, values in pivot.iterrows():

            f0, f1, f2, f3 = (
                values[name]
                for name in ("F0", "F1", "F2", "F3")
            )

            rows.append({
                "training_seed": seed,
                "metric": metric,
                "F1_minus_F0": f1 - f0,
                "F2_minus_F0": f2 - f0,
                "F3_minus_F2": f3 - f2,
                "F3_minus_F1": f3 - f1,
                "F3_minus_F0": f3 - f0,
                "interaction": f3 - f2 - f1 + f0,
            })

    return pd.DataFrame(rows)


def summarise(spec, spec_path, records, patients, source):

    baselines = {}
    competence_rows = []
    episode_frames = []
    action_frames = []
    evidence = []

    for record in records:

        condition = record["condition"]
        seed = record["seed"]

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
            raise RuntimeError("Invalid evaluation metrics")

        if condition == "F0":
            baselines[seed] = episodes.copy()
        else:
            verify_pair(baselines[seed], episodes)

        result = assess_policy(
            episodes, source["competence"]
        )

        common_random_tir = float(
            baselines[seed].loc[
                baselines[seed]["controller"] == "random",
                "tir_pct",
            ].mean()
        )

        common_improvement = (
            result["mean_tir_pct"] > result["initial_mean_tir_pct"]
            and result["mean_tir_pct"] > common_random_tir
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

        competence_rows.append({
            "condition": condition,
            "training_seed": seed,
            **result,
            "common_random_tir": common_random_tir,
            "pass_common_improvement": common_improvement,
            "passed_common": (
                physiological_checks and common_improvement
            ),
        })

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

        evidence.append({
            "condition": condition,
            **provenance,
        })

    policies = pd.DataFrame(competence_rows)

    if policies.duplicated(
        ["condition", "training_seed"]
    ).any():
        raise RuntimeError("Duplicate policy results")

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
    )

    action_summary = actions.groupby(
        ["condition", "training_seed", "patient_name"],
        as_index=False,
    ).mean(numeric_only=True).drop(columns=["episode_seed"])

    condition_summary = policies.groupby(
        "condition",
        as_index=False,
    ).agg(
        policies=("training_seed", "size"),
        passed_common=("passed_common", "sum"),
        passed_original=("passed", "sum"),
        mean_tir_pct=("mean_tir_pct", "mean"),
        sd_tir_pct=("mean_tir_pct", "std"),
        mean_tbr70_pct=("mean_tbr70_pct", "mean"),
        sd_tbr70_pct=("mean_tbr70_pct", "std"),
        mean_tbr54_pct=("mean_tbr54_pct", "mean"),
        terminations=("terminations", "sum"),
        mean_completion_pct=("mean_completion_pct", "mean"),
    )

    contrasts = factorial_effects(policies)

    eligible = condition_summary[
        (condition_summary["condition"] != "F0")
        & (condition_summary["policies"] == 3)
        & (condition_summary["passed_common"] == 3)
    ].sort_values(
        ["mean_tbr70_pct", "mean_tir_pct", "condition"],
        ascending=[True, False, True],
    )

    decision = {
        "advance": not eligible.empty,
        "eligible_conditions": eligible["condition"].tolist(),
        "selected_condition": (
            None if eligible.empty
            else str(eligible.iloc[0]["condition"])
        ),
    }

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    output = (
        root / "results/processed/EXP-7F"
        / "factorial_comparison" / run_id
    )

    output.mkdir(parents=True, exist_ok=False)

    outputs = {
        "policy_competence.csv": policies,
        "condition_summary.csv": condition_summary,
        "patient_summary.csv": patient_summary,
        "factorial_contrasts.csv": contrasts,
        "episodes.csv": episodes,
        "action_statistics.csv": actions,
        "action_summary.csv": action_summary,
    }

    for name, frame in outputs.items():
        frame.to_csv(output / name, index=False)

    save_json(output / "decision.json", decision)

    save_json(
        output / "provenance.json",
        {
            "config_sha256": sha256(spec_path),
            "preflight_provenance_sha256": sha256(
                PREFLIGHT / "provenance.json"
            ),
            "analysis_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                text=True,
            ).strip(),
            "sources": evidence,
            "output_sha256": {
                name: sha256(output / name)
                for name in [*outputs, "decision.json"]
            },
        },
    )

    print("\nCONDITION SUMMARY")
    print(condition_summary.to_string(index=False))

    print("\nPOLICY COMPETENCE")
    print(policies.to_string(index=False))

    print("\nFACTORIAL CONTRASTS")
    print(contrasts.to_string(index=False))

    print("\nADVANCEMENT DECISION")
    print(decision)

    print("\nSaved:", output.relative_to(root))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--config", required=True)

    parser.add_argument(
        "--stage",
        choices=["audit", "evaluate", "summarise"],
        required=True,
    )

    args = parser.parse_args()

    path = root / args.config
    spec = load_json(path)

    records, patients, source = audit(spec, path)

    if args.stage == "evaluate":

        evaluate([
            record for record in records
            if record["condition"] != "F0"
        ])

    elif args.stage == "summarise":

        summarise(
            spec, path, records, patients, source
        )


if __name__ == "__main__":
    main()
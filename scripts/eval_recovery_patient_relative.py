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

from scripts.prep_recovery_patient_relative import build_configs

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

from src.envs.simglucose_env import GlucoseControlEnv
from src.eval.rollout import run_episode, PPOController


class NominalPolicy:

    def predict(self, observation, deterministic=True):
        return np.array([0.0], dtype=np.float32), None


def audit(spec, spec_path):

    source = load_json(root / spec["source_spec"])

    historical, patients = audit_training(source)

    controls = {
        r["seed"]: r
        for r in historical
        if r["architecture"] == "MLP"
    }

    preflight_files = list(
        (root / "results/processed/EXP-7G/preflight")
        .glob("*/patient_settings.json")
    )

    if len(preflight_files) != 1:
        raise RuntimeError("Ambiguous or missing preflight")

    preflight_path = preflight_files[0]
    preflight = load_json(preflight_path)

    if preflight["specification_sha256"] != sha256(spec_path):
        raise RuntimeError("Preflight specification mismatch")

    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--", *SHARED_PATHS],
        cwd=root,
        text=True,
    ).strip()

    if dirty:
        raise RuntimeError("Uncommitted shared code changes")

    records = []

    for name, expected in build_configs(spec).items():

        path = root / spec["config_directory"] / f"{name}.json"

        config, env_config, env_path = load_experiment(path)

        if config != expected:
            raise RuntimeError("Candidate config mismatch")

        if preflight["config_sha256"][name] != sha256(path):
            raise RuntimeError("Config differs from preflight")

        if env_config["partition"] != "train":
            raise RuntimeError("Incorrect training partition")

        if env_config["learned_action_mode"] != "patient_relative":
            raise RuntimeError("Incorrect action representation")

        run = completed_run(root / config["output_directory"])

        summary = load_json(run / "summary.json")
        provenance = load_json(run / "provenance.json")

        seed = config["training"]["seed"]
        control = controls[seed]

        if summary["seed"] != seed:
            raise RuntimeError("Seed mismatch")

        if summary["actual_timesteps"] != 251904:
            raise RuntimeError("Incorrect interaction budget")

        if load_json(run / "experiment_config.json") != config:
            raise RuntimeError("Saved training config mismatch")

        if load_json(run / "environment_config.json") != env_config:
            raise RuntimeError("Saved environment mismatch")

        original_env = load_json(
            control["run"] / "environment_config.json"
        )

        expected_env = dict(original_env)
        expected_env["learned_action_mode"] = "patient_relative"

        if expected_env != env_config:
            raise RuntimeError("Unexpected environment changes")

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
                raise RuntimeError(f"Hash mismatch: {key}")

        if (
            preflight["patient_manifest_sha256"]
            != hashes["patient_manifest_sha256"]
        ):
            raise RuntimeError("Preflight manifest mismatch")

        old_provenance = load_json(
            control["run"] / "provenance.json"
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

        verify_shared_code(
            provenance["git_commit"],
            "HEAD",
        )

        records.append({
            "architecture": "MLP",
            "seed": seed,
            "run": run,
            "config": config,
            "training_commit": provenance["git_commit"],
            "actual_timesteps": summary["actual_timesteps"],
            "runtime_seconds": summary["training_runtime_seconds"],
            "checkpoint_sha256": sha256(run / "final_model.zip"),
            "initial_checkpoint_sha256": sha256(
                run / "initial_model.zip"
            ),
        })

    if len(records) != 3:
        raise RuntimeError("Incomplete candidate set")

    if len({r["training_commit"] for r in records}) != 1:
        raise RuntimeError("Different training revisions")

    print("\nEXP-7G TRAINING AUDIT")

    for record in records:
        print(
            record["seed"],
            record["run"].name,
            record["actual_timesteps"],
            record["runtime_seconds"],
        )

    print(
        "Total transitions:",
        sum(r["actual_timesteps"] for r in records),
    )

    print(
        "Aggregate worker-hours:",
        sum(r["runtime_seconds"] for r in records) / 3600,
    )

    return records, controls, patients, source, preflight_path


def evaluate_nominal(records, patients, source):

    configs = [
        load_json(r["run"] / "environment_config.json")
        for r in records
    ]

    if any(c != configs[0] for c in configs[1:]):
        raise RuntimeError("Different candidate environments")

    config = dict(configs[0])
    config["partition"] = "validation"

    env = GlucoseControlEnv(config)

    rows = []
    trajectories = []

    try:

        if set(env.patients) != set(patients):
            raise RuntimeError("Incorrect validation population")

        for patient in patients:

            for seed in source["validation"]["episode_seeds"]:

                controller = PPOController(NominalPolicy())

                metrics, steps = run_episode(
                    env=env,
                    controller=controller,
                    patient_name=patient,
                    episode_seed=seed,
                    gymnasium_seed=source["validation"]["gymnasium_seed"],
                )

                metrics["controller"] = "nominal"

                nominal = env.nominal_basal

                if nominal is None:
                    raise RuntimeError("Missing patient calibration")

                for step in steps:

                    if not np.isclose(
                        step["requested_basal"],
                        nominal,
                        rtol=0,
                        atol=1e-12,
                    ):
                        raise RuntimeError("Nonconstant nominal action")

                    if step["requested_bolus"] != 0.0:
                        raise RuntimeError("Unexpected nominal bolus")

                    step["controller"] = "nominal"
                    step["nominal_basal"] = nominal

                metrics["nominal_basal"] = nominal

                rows.append(metrics)
                trajectories.extend(steps)

    finally:
        env.close()

    episodes = pd.DataFrame(rows)
    steps = pd.DataFrame(trajectories)

    expected = (
        len(patients)
        * len(source["validation"]["episode_seeds"])
    )

    if len(episodes) != expected:
        raise RuntimeError("Incomplete nominal evaluation")

    return episodes, steps


def verify_nominal_pair(learned, nominal):

    keys = ["patient_name", "episode_seed"]

    columns = keys + [
        "gymnasium_seed",
        "initial_bg",
        "patient_component_seed",
        "sensor_component_seed",
        "scenario_component_seed",
    ]

    final = learned[learned["controller"] == "ppo"]

    pd.testing.assert_frame_equal(
        final[columns].sort_values(keys).reset_index(drop=True),
        nominal[columns].sort_values(keys).reset_index(drop=True),
        check_exact=False,
        atol=1e-8,
        rtol=0,
    )


def summarise(
    records,
    controls,
    patients,
    source,
    spec_path,
    preflight_path,
):

    nominal, nominal_steps = evaluate_nominal(
        records, patients, source
    )

    nominal_tir = float(nominal["tir_pct"].mean())
    nominal_tbr = float(nominal["tbr_70_pct"].mean())

    rows = []
    episode_frames = []
    action_frames = []
    evidence = []

    for record in records:

        seed = record["seed"]

        old, old_actions, old_evidence = read_evaluation(
            controls[seed], patients, source
        )

        new, new_actions, new_evidence = read_evaluation(
            record, patients, source
        )

        verify_pair(old, new)
        verify_nominal_pair(new, nominal)

        previous = assess_policy(old, source["competence"])
        current = assess_policy(new, source["competence"])

        common_random = float(
            old.loc[
                old["controller"] == "random",
                "tir_pct",
            ].mean()
        )

        physiological_pass = all(
            current[key]
            for key in (
                "pass_tir",
                "pass_pooled_tbr",
                "pass_patient_tbr",
                "pass_terminations",
                "pass_completion",
            )
        )

        common_improvement = (
            current["mean_tir_pct"]
            > current["initial_mean_tir_pct"]
            and current["mean_tir_pct"] > common_random
        )

        nominal_improvement = (
            current["mean_tir_pct"] > nominal_tir
            and current["mean_tbr70_pct"] <= nominal_tbr
        )

        passed_common = (
            physiological_pass and common_improvement
        )

        rows.append({
            "training_seed": seed,
            **current,
            "control_tir": previous["mean_tir_pct"],
            "control_tbr70": previous["mean_tbr70_pct"],
            "delta_tir": (
                current["mean_tir_pct"]
                - previous["mean_tir_pct"]
            ),
            "delta_tbr70": (
                current["mean_tbr70_pct"]
                - previous["mean_tbr70_pct"]
            ),
            "common_random_tir": common_random,
            "nominal_tir": nominal_tir,
            "nominal_tbr70": nominal_tbr,
            "delta_tir_vs_nominal": (
                current["mean_tir_pct"] - nominal_tir
            ),
            "delta_tbr70_vs_nominal": (
                current["mean_tbr70_pct"] - nominal_tbr
            ),
            "passed_common": passed_common,
            "pass_nominal_improvement": nominal_improvement,
            "advance_policy": (
                bool(current["passed"])
                and passed_common
                and nominal_improvement
            ),
        })

        for label, frame, actions, provenance in (
            ("absolute", old, old_actions, old_evidence),
            ("relative", new, new_actions, new_evidence),
        ):

            episode_frames.append(
                frame.assign(
                    condition=label,
                    training_seed=seed,
                )
            )

            action_frames.append(
                actions.assign(
                    condition=label,
                    training_seed=seed,
                )
            )

            evidence.append({
                "condition": label,
                **provenance,
            })

    comparison = pd.DataFrame(rows)

    episodes = pd.concat(episode_frames, ignore_index=True)
    actions = pd.concat(action_frames, ignore_index=True)

    patient_summary = episodes.groupby(
        [
            "condition",
            "training_seed",
            "controller",
            "patient_name",
        ],
        as_index=False,
    ).agg(
        mean_tir_pct=("tir_pct", "mean"),
        mean_tbr70_pct=("tbr_70_pct", "mean"),
        mean_tbr54_pct=("tbr_54_pct", "mean"),
        terminations=("terminated", "sum"),
        mean_completion_pct=("completion_pct", "mean"),
    )

    nominal_summary = nominal.groupby(
        "patient_name",
        as_index=False,
    ).agg(
        mean_tir_pct=("tir_pct", "mean"),
        mean_tbr70_pct=("tbr_70_pct", "mean"),
        mean_tbr54_pct=("tbr_54_pct", "mean"),
        terminations=("terminated", "sum"),
        mean_completion_pct=("completion_pct", "mean"),
    )

    decision = {
        "advance": bool(comparison["advance_policy"].all()),
        "passed_original": int(comparison["passed"].sum()),
        "passed_common": int(comparison["passed_common"].sum()),
        "beat_nominal": int(comparison["pass_nominal_improvement"].sum()),
        "mean_delta_tir": float(comparison["delta_tir"].mean()),
        "mean_delta_tbr70": float(comparison["delta_tbr70"].mean()),
    }

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    output = (
        root / "results/processed/EXP-7G"
        / "patient_relative_comparison" / run_id
    )

    output.mkdir(parents=True, exist_ok=False)

    files = {
        "policy_comparison.csv": comparison,
        "patient_summary.csv": patient_summary,
        "episodes.csv": episodes,
        "action_statistics.csv": actions,
        "nominal_episodes.csv": nominal,
        "nominal_steps.csv": nominal_steps,
        "nominal_summary.csv": nominal_summary,
    }

    for name, frame in files.items():
        frame.to_csv(output / name, index=False)

    save_json(output / "decision.json", decision)

    save_json(
        output / "provenance.json",
        {
            "config_sha256": sha256(spec_path),
            "preflight_sha256": sha256(preflight_path),
            "analysis_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                text=True,
            ).strip(),
            "sources": evidence,
            "nominal_episode_count": len(nominal),
            "nominal_decisions": len(nominal_steps),
            "output_sha256": {
                name: sha256(output / name)
                for name in [*files, "decision.json"]
            },
        },
    )

    print("\nCONSTANT NOMINAL BASAL")
    print(nominal_summary.to_string(index=False))

    print("\nPOLICY COMPARISON")
    print(comparison.to_string(index=False))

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

    records, controls, patients, source, preflight_path = (
        audit(spec, path)
    )

    if args.stage == "evaluate":

        evaluate(records)

    elif args.stage == "summarise":

        summarise(
            records,
            controls,
            patients,
            source,
            path,
            preflight_path,
        )


if __name__ == "__main__":
    main()
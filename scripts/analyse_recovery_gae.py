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

from scripts.prep_recovery_gae import build_configs

from scripts.eval_recovery_population import (
    audit_training,
    completed_run,
    locate_evaluation,
    validate_episode_grid,
    assess_policy,
)


SHARED_PATHS = [
    "src",
    "scripts/train_glucose.py",
    "scripts/evaluate_glucose.py",
    "manifests",
    "requirements-lock.txt",
    "configs/exp_1_environment.json",
]


def verify_shared_code(first, second):

    subprocess.run(
        [
            "git", "diff", "--quiet",
            first, second, "--", *SHARED_PATHS,
        ],
        cwd=root,
        check=True,
    )


def advancement_rule(paired):

    return {
        "all_seeds_reduce_tbr70": bool(
            (paired["delta_tbr70"] < 0).all()
        ),
        "mean_tir_improves": bool(
            paired["delta_tir"].mean() > 0
        ),
        "no_additional_terminations": bool(
            (paired["delta_terminations"] <= 0).all()
        ),
    }


def audit_candidate(spec, name, expected, control):

    path = (
        root / spec["config_directory"]
        / f"{name}.json"
    )

    config, env_config, env_path = load_experiment(path)

    if config != expected:
        raise RuntimeError(
            f"{name}: unexpected candidate configuration"
        )

    run = completed_run(
        root / config["output_directory"]
    )

    summary = load_json(run / "summary.json")
    provenance = load_json(run / "provenance.json")

    if load_json(run / "experiment_config.json") != config:
        raise RuntimeError("Saved configuration mismatch")

    if load_json(run / "environment_config.json") != env_config:
        raise RuntimeError("Saved environment mismatch")

    if env_config != load_json(
        control["run"] / "environment_config.json"
    ):
        raise RuntimeError("Control environment mismatch")

    if summary["seed"] != control["seed"]:
        raise RuntimeError("Training seed mismatch")

    if summary["actual_timesteps"] != control["actual_timesteps"]:
        raise RuntimeError("Training budget mismatch")

    expected_hashes = {
        "config_sha256": sha256(path),
        "base_environment_sha256": sha256(env_path),
        "patient_manifest_sha256": sha256(
            root / env_config["patient_manifest"]
        ),
        "scenario_manifest_sha256": sha256(
            root / env_config["scenario_manifest"]
        ),
    }

    for key, value in expected_hashes.items():
        if provenance[key] != value:
            raise RuntimeError(
                f"Provenance mismatch: {key}"
            )

    control_provenance = load_json(
        control["run"] / "provenance.json"
    )

    for key in (
        "python_version",
        "packages",
        "torch_version",
        "torch_threads",
        "execution_device",
    ):
        if provenance[key] != control_provenance[key]:
            raise RuntimeError(
                f"Runtime environment mismatch: {key}"
            )

    verify_shared_code(
        control["training_commit"],
        provenance["git_commit"],
    )

    return {
        "architecture": "LSTM",
        "seed": summary["seed"],
        "run": run,
        "config": config,
        "training_commit": provenance["git_commit"],
        "actual_timesteps": summary["actual_timesteps"],
        "checkpoint_sha256": sha256(
            run / "final_model.zip"
        ),
        "initial_checkpoint_sha256": sha256(
            run / "initial_model.zip"
        ),
    }


def action_statistics(steps):

    rows = []

    final = steps[steps["controller"] == "ppo"]

    for (patient, seed), episode in final.groupby(
        ["patient_name", "episode_seed"]
    ):

        glucose = episode["pre_action_cgm"].to_numpy(
            dtype=float
        )

        action = episode["applied_insulin_rate"].to_numpy(
            dtype=float
        )

        if not (
            np.isfinite(glucose).all()
            and np.isfinite(action).all()
        ):
            raise RuntimeError("Non-finite trajectory values")

        mean = float(action.mean())
        std = float(action.std(ddof=0))

        glucose_std = float(glucose.std(ddof=0))

        covariance = float(np.mean(
            (glucose - glucose.mean())
            * (action - mean)
        ))

        rows.append({
            "patient_name": patient,
            "episode_seed": seed,
            "decisions": len(episode),
            "mean_action": mean,
            "action_sd": std,
            "action_cv_pct": (
                100 * std / mean
                if mean > 0 else np.nan
            ),
            "cgm_action_correlation": (
                covariance / (glucose_std * std)
                if glucose_std > 0 and std > 0
                else np.nan
            ),
            "cgm_action_slope": (
                covariance / glucose_std**2
                if glucose_std > 0 else np.nan
            ),
        })

    return pd.DataFrame(rows)


def read_evaluation(record, patients, source):

    directory = locate_evaluation(record)

    episodes = pd.read_csv(
        directory / "episodes.csv"
    )

    steps = pd.read_csv(
        directory / "steps.csv"
    )

    validate_episode_grid(
        episodes,
        patients,
        source["validation"],
    )

    keys = [
        "patient_name",
        "episode_seed",
        "controller",
    ]

    if steps.duplicated(keys + ["decision"]).any():
        raise RuntimeError("Duplicate decisions")

    counts = steps.groupby(keys).size()

    expected = episodes.set_index(keys)[
        "completed_steps"
    ]

    pd.testing.assert_series_equal(
        counts.sort_index(),
        expected.sort_index(),
        check_names=False,
    )

    summary = load_json(directory / "summary.json")

    if summary["episodes"] != len(episodes):
        raise RuntimeError("Episode count mismatch")

    if summary["decisions"] != len(steps):
        raise RuntimeError("Decision count mismatch")

    provenance = load_json(
        directory / "provenance.json"
    )

    verify_shared_code(
        record["training_commit"],
        provenance["evaluation_commit"],
    )

    evidence = {
        "training_seed": record["seed"],
        "training_run": str(
            record["run"].relative_to(root)
        ),
        "evaluation_run": str(
            directory.relative_to(root)
        ),
        "training_commit": record["training_commit"],
        "evaluation_commit": provenance[
            "evaluation_commit"
        ],
        "checkpoint_sha256": record[
            "checkpoint_sha256"
        ],
        "initial_checkpoint_sha256": record[
            "initial_checkpoint_sha256"
        ],
        "episodes_sha256": sha256(
            directory / "episodes.csv"
        ),
        "steps_sha256": sha256(
            directory / "steps.csv"
        ),
    }

    return episodes, action_statistics(steps), evidence


def verify_pair(first, second):

    keys = [
        "patient_name",
        "episode_seed",
        "controller",
    ]

    columns = keys + [
        "gymnasium_seed",
        "initial_bg",
        "patient_component_seed",
        "sensor_component_seed",
        "scenario_component_seed",
        "random_policy_seed",
    ]

    pd.testing.assert_frame_equal(
        first[columns].sort_values(keys).reset_index(drop=True),
        second[columns].sort_values(keys).reset_index(drop=True),
        check_exact=False,
        atol=1e-8,
        rtol=0,
    )


def analyse(spec, spec_path):

    source = load_json(root / spec["source_spec"])

    controls, patients = audit_training(source)

    controls = {
        record["seed"]: record
        for record in controls
        if record["architecture"] == "LSTM"
    }

    paired_rows = []
    competence_rows = []
    action_frames = []
    episode_frames = []
    evidence = []

    for name, config in build_configs(spec).items():

        seed = config["training"]["seed"]

        control = controls[seed]

        candidate = audit_candidate(
            spec, name, config, control
        )

        first, first_actions, first_evidence = (
            read_evaluation(
                control, patients, source
            )
        )

        second, second_actions, second_evidence = (
            read_evaluation(
                candidate, patients, source
            )
        )

        verify_pair(first, second)

        results = {}

        for label, frame, actions, provenance in (
            ("lambda_095", first, first_actions, first_evidence),
            ("lambda_097", second, second_actions, second_evidence),
        ):

            result = assess_policy(
                frame, source["competence"]
            )

            results[label] = result

            competence_rows.append({
                "training_seed": seed,
                "condition": label,
                **result,
            })

            episode_frames.append(
                frame.assign(
                    training_seed=seed,
                    condition=label,
                )
            )

            action_frames.append(
                actions.assign(
                    training_seed=seed,
                    condition=label,
                )
            )

            evidence.append({
                "condition": label,
                **provenance,
            })

        old = results["lambda_095"]
        new = results["lambda_097"]

        paired_rows.append({
            "training_seed": seed,
            "control_tir": old["mean_tir_pct"],
            "candidate_tir": new["mean_tir_pct"],
            "delta_tir": (
                new["mean_tir_pct"]
                - old["mean_tir_pct"]
            ),
            "control_tbr70": old["mean_tbr70_pct"],
            "candidate_tbr70": new["mean_tbr70_pct"],
            "delta_tbr70": (
                new["mean_tbr70_pct"]
                - old["mean_tbr70_pct"]
            ),
            "delta_tbr54": (
                new["mean_tbr54_pct"]
                - old["mean_tbr54_pct"]
            ),
            "delta_terminations": (
                new["terminations"]
                - old["terminations"]
            ),
            "candidate_passed": new["passed"],
        })

    paired = pd.DataFrame(paired_rows)

    competence = pd.DataFrame(competence_rows)

    episodes = pd.concat(
        episode_frames, ignore_index=True
    )

    actions = pd.concat(
        action_frames, ignore_index=True
    )

    action_summary = actions.groupby(
        ["condition", "training_seed", "patient_name"],
        as_index=False,
    ).mean(numeric_only=True).drop(
        columns=["episode_seed"]
    )

    patient_summary = episodes.groupby(
        [
            "condition",
            "training_seed",
            "patient_name",
            "controller",
        ],
        as_index=False,
    ).agg(
        mean_tir_pct=("tir_pct", "mean"),
        mean_tbr70_pct=("tbr_70_pct", "mean"),
        mean_tbr54_pct=("tbr_54_pct", "mean"),
        terminations=("terminated", "sum"),
        mean_completion_pct=("completion_pct", "mean"),
    )

    checks = advancement_rule(paired)

    decision = {
        "checks": checks,
        "advance": all(checks.values()),
        "mean_delta_tir": float(
            paired["delta_tir"].mean()
        ),
        "mean_delta_tbr70": float(
            paired["delta_tbr70"].mean()
        ),
        "candidate_passed_policies": int(
            paired["candidate_passed"].sum()
        ),
    }

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    output = (
        root / "results/processed/EXP-7E"
        / "gae_comparison" / run_id
    )

    output.mkdir(parents=True, exist_ok=False)

    outputs = {
        "paired_contrasts.csv": paired,
        "policy_competence.csv": competence,
        "episodes.csv": episodes,
        "patient_summary.csv": patient_summary,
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
            "source_config_sha256": sha256(
                root / spec["source_spec"]
            ),
            "analysis_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                text=True,
            ).strip(),
            "sources": evidence,
            "output_sha256": {
                name: sha256(output / name)
                for name in [
                    *outputs,
                    "decision.json",
                ]
            },
        },
    )

    print("\nPAIRED COMPARISON")
    print(paired.to_string(index=False))

    print("\nACTION SUMMARY")
    print(action_summary.to_string(index=False))

    print("\nADVANCEMENT DECISION")
    print(decision)

    print("\nSaved:", output.relative_to(root))


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)

    args = parser.parse_args()

    path = root / args.config

    analyse(load_json(path), path)


if __name__ == "__main__":
    main()
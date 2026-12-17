import argparse
import json
import subprocess
import sys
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


def completed_run(directory):
    runs = [
        path
        for path in directory.iterdir()
        if path.is_dir()
        and (path / "status.json").exists()
        and load_json(path / "status.json")[
            "status"
        ] == "completed"
    ]

    if len(runs) != 1:
        raise RuntimeError(
            f"Expected exactly one completed run in "
            f"{directory}; found {len(runs)}"
        )

    return runs[0]


def audit_training(spec):
    records = []
    commits = set()
    validation_patients = None

    for architecture in ("MLP", "LSTM"):
        for seed in spec["training_seeds"]:

            name = f"{architecture}_{seed}"

            path = (
                root / spec["config_directory"]
                / f"{name}.json"
            )

            config, env_config, env_path = (
                load_experiment(path)
            )

            if config["experiment_id"] != spec["experiment_id"]:
                raise RuntimeError("Wrong experiment")

            if config["training"]["seed"] != seed:
                raise RuntimeError("Wrong configured seed")

            expected_architecture = (
                "mlp"
                if architecture == "MLP"
                else "lstm_history"
            )

            if config["training"]["policy"]["architecture"] != (
                expected_architecture
            ):
                raise RuntimeError("Wrong architecture")

            if config["validation"] != spec["validation"]:
                raise RuntimeError("Wrong validation configuration")

            if config["training"]["total_timesteps"] != (
                spec["total_timesteps"]
            ):
                raise RuntimeError("Wrong configured budget")

            if env_config["partition"] != "train":
                raise RuntimeError("Invalid training partition")

            if env_config.get("training_patient") is not None:
                raise RuntimeError("Single-patient restriction remains")

            manifest = load_json(
                root / env_config["patient_manifest"]
            )

            if set(manifest["train"]) != set(
                spec["training_patients"]
            ):
                raise RuntimeError("Wrong training population")

            patients = tuple(manifest["validation"])

            if validation_patients is None:
                validation_patients = patients
            elif patients != validation_patients:
                raise RuntimeError("Validation population mismatch")

            run = completed_run(
                root / config["output_directory"]
            )

            summary = load_json(run / "summary.json")
            provenance = load_json(run / "provenance.json")

            if load_json(run / "experiment_config.json") != config:
                raise RuntimeError("Saved configuration mismatch")

            if load_json(run / "environment_config.json") != env_config:
                raise RuntimeError("Saved environment mismatch")

            if summary["actual_timesteps"] != spec["total_timesteps"]:
                raise RuntimeError("Incorrect actual training budget")

            if summary["seed"] != seed:
                raise RuntimeError("Incorrect actual training seed")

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

            for key, expected in expected_hashes.items():
                if provenance[key] != expected:
                    raise RuntimeError(
                        f"{name}: provenance mismatch: {key}"
                    )

            commits.add(provenance["git_commit"])

            records.append({
                "architecture": architecture,
                "seed": seed,
                "run": run,
                "config": config,
                "training_commit": provenance["git_commit"],
                "actual_timesteps": summary["actual_timesteps"],
                "runtime_seconds": summary[
                    "training_runtime_seconds"
                ],
                "steps_per_second": summary[
                    "training_steps_per_second"
                ],
                "checkpoint_sha256": sha256(
                    run / "final_model.zip"
                ),
                "initial_checkpoint_sha256": sha256(
                    run / "initial_model.zip"
                ),
            })

    if len(commits) != 1:
        raise RuntimeError("Different training code revisions")

    print("Completed training runs:", len(records))
    print("Training commit:", next(iter(commits)))
    print("Validation patients:", validation_patients)

    for record in records:
        print(
            record["architecture"],
            record["seed"],
            record["run"].name,
            record["actual_timesteps"],
            f"{record['runtime_seconds']:.2f} seconds",
        )

    print(
        "Total transitions:",
        sum(r["actual_timesteps"] for r in records),
    )

    return records, validation_patients


def locate_evaluation(record, required=True):
    directory = record["run"] / "evaluation"

    completed = []

    if directory.exists():
        completed = [
            path
            for path in directory.iterdir()
            if path.is_dir()
            and (path / "status.json").exists()
            and load_json(path / "status.json")[
                "status"
            ] == "completed"
        ]

    if not completed and not required:
        return None

    if len(completed) != 1:
        raise RuntimeError(
            f"Expected one completed evaluation in "
            f"{directory}; found {len(completed)}"
        )

    path = completed[0]

    provenance = load_json(path / "provenance.json")

    for key in (
        "training_commit",
        "checkpoint_sha256",
        "initial_checkpoint_sha256",
    ):
        if provenance[key] != record[key]:
            raise RuntimeError(
                f"Evaluation provenance mismatch: {key}"
            )

    if provenance["training_run"] != record["run"].name:
        raise RuntimeError("Wrong evaluated training run")

    if provenance["validation_config"] != (
        record["config"]["validation"]
    ):
        raise RuntimeError("Evaluation configuration mismatch")

    return path


def evaluate(records):
    for record in records:

        existing = locate_evaluation(
            record,
            required=False,
        )

        if existing is not None:
            print("Already evaluated:", existing)
            continue

        print("Evaluating:", record["run"], flush=True)

        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.evaluate_glucose",
                "--run-dir",
                str(record["run"].relative_to(root)),
            ],
            cwd=root,
            check=True,
        )

        locate_evaluation(record)


def validate_episode_grid(frame, patients, validation):
    columns = [
        "patient_name",
        "episode_seed",
        "controller",
    ]

    expected = {
        (patient, seed, controller)
        for patient in patients
        for seed in validation["episode_seeds"]
        for controller in validation["controllers"]
    }

    actual = set(
        frame[columns].itertuples(
            index=False, name=None
        )
    )

    if actual != expected or len(frame) != len(expected):
        raise RuntimeError(
            "Missing, unexpected or duplicate episodes"
        )


def assess_policy(frame, rules):
    final = frame[frame["controller"] == "ppo"]
    initial = frame[frame["controller"] == "initial_ppo"]
    random = frame[frame["controller"] == "random"]

    patient_tbr = final.groupby(
        "patient_name"
    )["tbr_70_pct"].mean()

    tir = float(final["tir_pct"].mean())
    tbr = float(final["tbr_70_pct"].mean())
    worst_tbr = float(patient_tbr.max())

    initial_tir = float(initial["tir_pct"].mean())
    random_tir = float(random["tir_pct"].mean())

    terminations = int(final["terminated"].sum())

    checks = {
        "pass_tir": (
            tir >= rules["minimum_pooled_tir_pct"]
        ),
        "pass_pooled_tbr": (
            tbr <= rules["maximum_pooled_tbr70_pct"]
        ),
        "pass_patient_tbr": (
            worst_tbr <= rules["maximum_patient_tbr70_pct"]
        ),
        "pass_terminations": (
            terminations <= rules["maximum_terminations"]
        ),
        "pass_completion": (
            not rules["require_full_completion"]
            or bool((final["completion_pct"] == 100).all())
        ),
        "pass_improvement": (
            not rules[
                "require_improvement_over_initial_and_random"
            ]
            or (tir > initial_tir and tir > random_tir)
        ),
    }

    return {
        "mean_tir_pct": tir,
        "mean_tbr70_pct": tbr,
        "worst_patient_tbr70_pct": worst_tbr,
        "mean_tbr54_pct": float(final["tbr_54_pct"].mean()),
        "terminations": terminations,
        "mean_completion_pct": float(
            final["completion_pct"].mean()
        ),
        "initial_mean_tir_pct": initial_tir,
        "random_mean_tir_pct": random_tir,
        **checks,
        "passed": all(checks.values()),
    }


def summarise(spec, spec_path, records, patients):
    episode_frames = []
    competence_rows = []
    evidence = []
    evaluation_commits = set()

    pairing_reference = None

    pairing_columns = [
        "patient_name",
        "episode_seed",
        "controller",
        "gymnasium_seed",
        "initial_bg",
        "patient_component_seed",
        "sensor_component_seed",
        "scenario_component_seed",
        "random_policy_seed",
    ]

    for record in records:

        path = locate_evaluation(record)

        provenance = load_json(path / "provenance.json")
        evaluation_commits.add(
            provenance["evaluation_commit"]
        )

        summary = load_json(path / "summary.json")

        frame = pd.read_csv(path / "episodes.csv")

        validate_episode_grid(
            frame,
            patients,
            spec["validation"],
        )

        if summary["partition"] != "validation":
            raise RuntimeError("Wrong evaluation partition")

        if summary["episodes"] != len(frame):
            raise RuntimeError("Episode count mismatch")

        if summary["decisions"] != frame["completed_steps"].sum():
            raise RuntimeError("Decision count mismatch")

        metrics = frame[
            [
                "tir_pct",
                "tbr_70_pct",
                "tbr_54_pct",
                "completion_pct",
            ]
        ].to_numpy(dtype=float)

        if (
            not np.isfinite(metrics).all()
            or (metrics < 0).any()
            or (metrics > 100).any()
        ):
            raise RuntimeError("Invalid episode metrics")

        paired = frame[pairing_columns].sort_values(
            ["patient_name", "episode_seed", "controller"]
        ).reset_index(drop=True)

        if pairing_reference is None:
            pairing_reference = paired
        else:
            pd.testing.assert_frame_equal(
                pairing_reference,
                paired,
                check_exact=False,
                rtol=0,
                atol=1e-8,
            )

        competence_rows.append({
            "architecture": record["architecture"],
            "seed": record["seed"],
            **assess_policy(frame, spec["competence"]),
        })

        frame["architecture"] = record["architecture"]
        frame["training_seed"] = record["seed"]

        episode_frames.append(frame)

        evidence.append({
            "architecture": record["architecture"],
            "seed": record["seed"],
            "training_run": str(
                record["run"].relative_to(root)
            ),
            "evaluation_run": str(path.relative_to(root)),
            "training_commit": record["training_commit"],
            "evaluation_commit": provenance["evaluation_commit"],
            "training_runtime_seconds": record["runtime_seconds"],
            "checkpoint_sha256": record["checkpoint_sha256"],
            "initial_checkpoint_sha256": record[
                "initial_checkpoint_sha256"
            ],
            "episodes_sha256": sha256(path / "episodes.csv"),
            "steps_sha256": sha256(path / "steps.csv"),
            "training_provenance_sha256": sha256(
                record["run"] / "provenance.json"
            ),
            "evaluation_provenance_sha256": sha256(
                path / "provenance.json"
            ),
        })

    if len(evaluation_commits) != 1:
        raise RuntimeError("Different evaluation code revisions")

    episodes = pd.concat(
        episode_frames,
        ignore_index=True,
    )

    competence = pd.DataFrame(competence_rows)

    patient_summary = episodes.groupby(
        [
            "architecture",
            "training_seed",
            "patient_name",
            "controller",
        ],
        as_index=False,
    ).agg(
        episodes=("episode_seed", "size"),
        mean_tir_pct=("tir_pct", "mean"),
        mean_tbr70_pct=("tbr_70_pct", "mean"),
        mean_tbr54_pct=("tbr_54_pct", "mean"),
        terminations=("terminated", "sum"),
        mean_completion_pct=("completion_pct", "mean"),
        mean_insulin_rate=("mean_insulin_rate", "mean"),
    )

    final = patient_summary[
        patient_summary["controller"] == "ppo"
    ]

    keys = ["training_seed", "patient_name"]

    columns = keys + [
        "mean_tir_pct",
        "mean_tbr70_pct",
        "mean_tbr54_pct",
        "terminations",
        "mean_completion_pct",
    ]

    paired = final.loc[
        final["architecture"] == "LSTM",
        columns,
    ].merge(
        final.loc[
            final["architecture"] == "MLP",
            columns,
        ],
        on=keys,
        suffixes=("_LSTM", "_MLP"),
        validate="one_to_one",
    )

    if len(paired) != (
        len(spec["training_seeds"]) * len(patients)
    ):
        raise RuntimeError("Incomplete paired comparison")

    for metric in columns[len(keys):]:
        paired[f"{metric}_difference"] = (
            paired[f"{metric}_LSTM"]
            - paired[f"{metric}_MLP"]
        )

    architecture_summary = competence.groupby(
        "architecture",
        as_index=False,
    ).agg(
        policies=("seed", "size"),
        passed_policies=("passed", "sum"),
        mean_tir_pct=("mean_tir_pct", "mean"),
        sd_tir_pct=("mean_tir_pct", "std"),
        mean_tbr70_pct=("mean_tbr70_pct", "mean"),
        sd_tbr70_pct=("mean_tbr70_pct", "std"),
        terminations=("terminations", "sum"),
    )

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    output = (
        root / "results/processed"
        / spec["experiment_id"]
        / "population_summary"
        / run_id
    )

    output.mkdir(parents=True, exist_ok=False)

    outputs = {
        "episodes.csv": episodes,
        "policy_competence.csv": competence,
        "patient_summary.csv": patient_summary,
        "paired_contrasts.csv": paired,
        "architecture_summary.csv": architecture_summary,
    }

    for name, frame in outputs.items():
        frame.to_csv(output / name, index=False)

    save_json(output / "config.json", spec)

    save_json(
        output / "provenance.json",
        {
            "experiment_id": spec["experiment_id"],
            "config_sha256": sha256(spec_path),
            "analysis_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                text=True,
            ).strip(),
            "sources": evidence,
            "output_sha256": {
                name: sha256(output / name)
                for name in outputs
            },
        },
    )

    print("\nPOLICY COMPETENCE")
    print(competence.to_string(index=False))

    print("\nARCHITECTURE SUMMARY")
    print(architecture_summary.to_string(index=False))

    print("\nPAIRED CONTRASTS")
    print(paired.to_string(index=False))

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

    spec_path = root / args.config
    spec = load_json(spec_path)

    records, patients = audit_training(spec)

    if args.stage == "evaluate":
        evaluate(records)

    elif args.stage == "summarise":
        summarise(
            spec,
            spec_path,
            records,
            patients,
        )


if __name__ == "__main__":
    main()
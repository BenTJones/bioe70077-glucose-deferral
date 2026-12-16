import argparse
import copy
import time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from scripts.train_glucose import (
    root,
    load_json,
    save_json,
    sha256,
    collect_provenance,
)
from scripts.prep_recovery_feasibility import (
    verified_candidates,
)
from src.envs.simglucose_env import GlucoseControlEnv
from src.envs.development_eval_env import (
    DevelopmentEvaluationEnv,
)
from src.eval.rollout import (
    PPOController,
    RandomController,
    NativeReferenceController,
    run_episode,
)

def find_completed_run(experiment):
    directory = root / experiment["output_directory"]

    runs = [
        path for path in directory.iterdir()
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


def load_candidate(
    name,
    path,
    experiment,
    env_config,
    env_path,
):
    run = find_completed_run(experiment)

    if load_json(run / "experiment_config.json") != experiment:
        raise RuntimeError("Training configuration mismatch")

    if load_json(run / "environment_config.json") != env_config:
        raise RuntimeError("Training environment mismatch")

    provenance = load_json(run / "provenance.json")
    summary = load_json(run / "summary.json")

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
                f"Training provenance mismatch: {key}"
            )

    if summary["actual_timesteps"] != (
        experiment["training"]["total_timesteps"]
    ):
        raise RuntimeError("Incorrect training budget")

    if summary["seed"] != experiment["training"]["seed"]:
        raise RuntimeError("Incorrect training seed")

    models = {}
    hashes = {}

    for stage in ("initial", "final"):
        checkpoint = run / f"{stage}_model.zip"

        hashes[checkpoint.name] = sha256(checkpoint)

        models[f"{name}_{stage}"] = PPO.load(
            checkpoint,
            device="cpu",
        )

    evidence = {
        "run_directory": str(run.relative_to(root)),
        "training_commit": provenance["git_commit"],
        "config_sha256": sha256(path),
        "training_provenance_sha256": sha256(
            run / "provenance.json"
        ),
        "training_summary_sha256": sha256(
            run / "summary.json"
        ),
        "checkpoint_sha256": hashes,
    }

    return models, evidence


def append_csv(frame, path):
    frame.to_csv(
        path,
        mode="a",
        index=False,
        header=not path.exists(),
    )


def observed_glucose_metrics(rows):
    bg = np.asarray(
        [row["bg"] for row in rows],
        dtype=float,
    )

    durations = np.asarray(
        [row["sample_time"] for row in rows],
        dtype=float,
    )

    if (
        not np.isfinite(bg).all()
        or not np.isfinite(durations).all()
        or np.any(durations <= 0)
    ):
        raise RuntimeError("Invalid episode observations")

    tir = 100 * durations[
        (bg >= 70) & (bg <= 180)
    ].sum() / durations.sum()

    tbr = 100 * durations[
        bg < 70
    ].sum() / durations.sum()

    return float(tir), float(tbr)


def competence_assessment(
    episodes,
    candidate,
    spec,
):
    patient = spec["training_patient"]

    subset = episodes[
        episodes["patient_name"] == patient
    ]

    final = subset[
        subset["controller"] == f"{candidate}_final"
    ]

    initial = subset[
        subset["controller"] == f"{candidate}_initial"
    ]

    random = subset[
        subset["controller"] == "random"
    ]

    n = len(spec["validation"]["episode_seeds"])

    if not len(final) == len(initial) == len(random) == n:
        raise RuntimeError("Incomplete competence evaluation")

    rules = spec["competence"]

    tir = float(final["observed_tir_pct"].mean())
    tbr = float(final["observed_tbr70_pct"].mean())

    terminations = int(
        final["terminated"].sum()
    )

    initial_tir = float(
        initial["observed_tir_pct"].mean()
    )

    random_tir = float(
        random["observed_tir_pct"].mean()
    )

    checks = {
        "tir": tir >= rules["minimum_mean_tir_pct"],
        "tbr70": tbr <= rules["maximum_mean_tbr70_pct"],
        "terminations": (
            terminations <= rules["maximum_terminations"]
        ),
        "completion": (
            not rules["require_full_completion"]
            or bool(np.allclose(
                final["completion_pct"], 100.0
            ))
        ),
        "improvement": (
            not rules[
                "require_improvement_over_initial_and_random"
            ]
            or (tir > initial_tir and tir > random_tir)
        ),
    }

    return {
        "candidate": candidate,
        "patient_name": patient,
        "episodes": n,
        "mean_tir_pct": tir,
        "mean_tbr70_pct": tbr,
        "terminations": terminations,
        "initial_mean_tir_pct": initial_tir,
        "random_mean_tir_pct": random_tir,
        "checks": checks,
        "passed": all(checks.values()),
    }


def evaluate(spec, spec_path):
    models = {}
    sources = {}
    common_config = None

    for name, path, experiment, config, env_path in (
        verified_candidates(spec)
    ):
        loaded, evidence = load_candidate(
            name, path, experiment, config, env_path
        )

        models.update(loaded)
        sources[name] = evidence

        if common_config is None:
            common_config = copy.deepcopy(config)
        elif config != common_config:
            raise RuntimeError(
                "Candidate environment mismatch"
            )

    if (
        sources["R0"]["training_commit"]
        != sources["R1"]["training_commit"]
    ):
        raise RuntimeError(
            "Candidates trained under different code commits"
        )

    if common_config["training_patient"] != (
        spec["training_patient"]
    ):
        raise RuntimeError("Incorrect training patient")

    common_config.pop("training_patient")
    common_config["partition"] = "validation"

    validation = spec["validation"]

    patients = [
        spec["training_patient"],
        *validation["patients"],
    ]

    seeds = validation["episode_seeds"]

    if len(set(patients)) != len(patients):
        raise RuntimeError("Duplicate evaluation patient")

    if len(set(seeds)) != len(seeds):
        raise RuntimeError("Duplicate evaluation scenario")

    torch.set_num_threads(1)

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    output = (
        root / spec["output_directory"]
        / "evaluation" / run_id
    )

    output.mkdir(parents=True, exist_ok=False)

    save_json(output / "config.json", spec)

    save_json(
        output / "environment_config.json",
        common_config,
    )

    provenance = collect_provenance(
        spec_path, env_path, common_config
    )

    provenance["source_runs"] = sources

    save_json(
        output / "provenance.json",
        provenance,
    )

    save_json(
        output / "status.json",
        {"status": "started"},
    )

    records = []
    start = time.perf_counter()

    try:
        for patient in patients:

            if patient == spec["training_patient"]:
                env = DevelopmentEvaluationEnv(
                    common_config,
                    patient_name=patient,
                )
                evaluation_type = "scenario_generalisation"

            else:
                env = GlucoseControlEnv(common_config)
                evaluation_type = "patient_generalisation"

            try:
                if patient not in env.patients:
                    raise RuntimeError(
                        "Patient outside evaluation partition"
                    )

                for episode_seed in seeds:

                    random_seed = int(
                        np.random.SeedSequence([
                            validation["random_policy_seed"],
                            episode_seed,
                        ]).generate_state(1)[0]
                    )

                    controllers = {
                        name: PPOController(model)
                        for name, model in models.items()
                    }

                    controllers.update({
                        "random": RandomController(
                            random_seed
                        ),
                        "reference":
                            NativeReferenceController(),
                    })

                    previous_meals = None
                    initial_bg = None

                    for name, controller in controllers.items():

                        metrics, rows = run_episode(
                            env=env,
                            controller=controller,
                            patient_name=patient,
                            episode_seed=episode_seed,
                            gymnasium_seed=validation[
                                "gymnasium_seed"
                            ],
                        )

                        tir, tbr = (
                            observed_glucose_metrics(rows)
                        )

                        meals = np.asarray([
                            row["meal"] for row in rows
                        ])

                        if initial_bg is None:
                            initial_bg = metrics["initial_bg"]
                        elif not np.isclose(
                            initial_bg,
                            metrics["initial_bg"],
                            atol=1e-8,
                            rtol=0,
                        ):
                            raise RuntimeError(
                                "Paired initial glucose mismatch"
                            )

                        if previous_meals is not None:
                            overlap = min(
                                len(meals),
                                len(previous_meals),
                            )

                            np.testing.assert_array_equal(
                                meals[:overlap],
                                previous_meals[:overlap],
                            )

                        if (
                            previous_meals is None
                            or len(meals) > len(previous_meals)
                        ):
                            previous_meals = meals

                        metadata = {
                            "controller": name,
                            "evaluation_type": evaluation_type,
                            "random_policy_seed": (
                                random_seed
                                if name == "random"
                                else None
                            ),
                        }

                        record = {
                            **metrics,
                            **metadata,
                            "observed_tir_pct": tir,
                            "observed_tbr70_pct": tbr,
                        }

                        records.append(record)

                        append_csv(
                            pd.DataFrame([record]),
                            output / "episodes.csv",
                        )

                        append_csv(
                            pd.DataFrame(rows).assign(
                                **metadata
                            ),
                            output / "steps.csv",
                        )

                        print(
                            patient,
                            episode_seed,
                            name,
                            f"TIR={tir:.2f}",
                            f"TBR70={tbr:.2f}",
                            f"terminated={metrics['terminated']}",
                        )

            finally:
                env.close()

        episodes = pd.DataFrame(records)

        expected = len(patients) * len(seeds) * 6

        if len(episodes) != expected:
            raise RuntimeError("Unexpected episode count")

        if episodes.duplicated([
            "patient_name",
            "episode_seed",
            "controller",
        ]).any():
            raise RuntimeError("Duplicate episode")

        summary = episodes.groupby(
            [
                "evaluation_type",
                "patient_name",
                "controller",
            ],
            as_index=False,
        ).agg(
            episodes=("episode_seed", "size"),
            mean_tir_pct=("observed_tir_pct", "mean"),
            mean_tbr70_pct=("observed_tbr70_pct", "mean"),
            terminations=("terminated", "sum"),
            mean_completion_pct=("completion_pct", "mean"),
        )

        summary.to_csv(
            output / "summary.csv",
            index=False,
        )

        columns = [
            "patient_name",
            "episode_seed",
            "observed_tir_pct",
            "observed_tbr70_pct",
        ]

        paired = episodes.loc[
            episodes["controller"] == "R1_final",
            columns,
        ].merge(
            episodes.loc[
                episodes["controller"] == "R0_final",
                columns,
            ],
            on=["patient_name", "episode_seed"],
            suffixes=("_R1", "_R0"),
            validate="one_to_one",
        )

        if len(paired) != len(patients) * len(seeds):
            raise RuntimeError("Incomplete paired comparison")

        for metric in (
            "observed_tir_pct",
            "observed_tbr70_pct",
        ):
            paired[f"{metric}_difference"] = (
                paired[f"{metric}_R1"]
                - paired[f"{metric}_R0"]
            )

        paired.to_csv(
            output / "paired_contrasts.csv",
            index=False,
        )

        competence = [
            competence_assessment(
                episodes, name, spec
            )
            for name in ("R0", "R1")
        ]

        save_json(
            output / "competence.json",
            competence,
        )

        save_json(
            output / "status.json",
            {
                "status": "completed",
                "episodes": len(episodes),
                "runtime_seconds": (
                    time.perf_counter() - start
                ),
                "output_sha256": {
                    path.name: sha256(path)
                    for path in output.iterdir()
                    if path.is_file()
                    and path.name != "status.json"
                },
            },
        )

        print("\nSUMMARY")
        print(summary.to_string(index=False))

        print("\nCOMPETENCE")
        print(load_json(output / "competence.json"))

        print("Saved:", output.relative_to(root))

    except BaseException as error:
        save_json(
            output / "status.json",
            {
                "status": "failed_or_interrupted",
                "completed_records": len(records),
                "error": str(error),
            },
        )
        raise


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", required=True)

    args = parser.parse_args()

    path = root / args.config

    evaluate(load_json(path), path)


if __name__ == "__main__":
    main()
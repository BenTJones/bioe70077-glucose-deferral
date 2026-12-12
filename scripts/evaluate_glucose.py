import argparse
import csv
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from src.envs.simglucose_env import GlucoseControlEnv
from src.eval.rollout import (
    PPOController,
    RandomController,
    ZeroController,
    NativeReferenceController,
    run_episode
)


root = Path(__file__).resolve().parents[1]

def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )

def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=4, allow_nan=False),
        encoding="utf-8"
    )

def save_csv(path, rows):
    if not rows:
        raise ValueError("Cannot save empty results")

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

def derive_random_seed(
    base_seed,
    patient_index,
    episode_seed
):
    sequence = np.random.SeedSequence([
        base_seed,
        patient_index,
        episode_seed
    ])

    return int(
        sequence.generate_state(1)[0]
    )

def build_controller(
    name,
    model,
    initial_model,
    random_seed
):
    if name == "ppo":
        return PPOController(model)

    if name == "initial_ppo":
        return PPOController(initial_model)

    if name == "random":
        return RandomController(random_seed)

    if name == "reference":
        return NativeReferenceController()

    if name == "zero":
        return ZeroController()

    raise ValueError(
        f"Unknown controller: {name}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-dir",
        required=True
    )
    
    parser.add_argument(
        "--diagnostic-config",
        type=str,
        default=None,
    )

    args = parser.parse_args()
    run_dir = (root / args.run_dir).resolve()

    status = load_json(
        run_dir / "status.json"
    )

    if status["status"] != "completed":
        raise ValueError(
            "Training run is not complete"
        )

    experiment = load_json(
        run_dir / "experiment_config.json"
    )

    env_config = load_json(
        run_dir / "environment_config.json"
    )

    training_provenance = load_json(
        run_dir / "provenance.json"
    )

    if env_config["partition"] != "train":
        raise ValueError(
            "Invalid saved training partition"
        )

    for name in ["patient", "scenario"]:
        manifest = root / env_config[
            f"{name}_manifest"
        ]

        expected_hash = training_provenance[
            f"{name}_manifest_sha256"
        ]

        if sha256(manifest) != expected_hash:
            raise ValueError(
                f"{name} manifest changed since training"
            )

    

    validation = dict(experiment["validation"])
    diagnostic_config = None
    if validation["partition"] != "validation":
        raise ValueError(
            "Only validation evaluation is enabled"
        )

    if args.diagnostic_config is not None:
        diagnostic_path = Path(
            args.diagnostic_config
        ).resolve()

        diagnostic_config = load_json(diagnostic_path)

        if diagnostic_config["partition"] != "train":
            raise ValueError(
                "Diagnostic evaluation must use training patients"
            )

        approved_runs = {
            (root / path).resolve()
            for path in diagnostic_config["runs"].values()
        }

        if run_dir.resolve() not in approved_runs:
            raise ValueError(
                "Run not registered for this diagnostic"
            )

        validation.update({
            "partition": "train",
            "episode_seeds": diagnostic_config["episode_seeds"],
            "gymnasium_seed": diagnostic_config["gymnasium_seed"],
            "random_policy_seed": (
                diagnostic_config["random_policy_seed"]
            ),
            "controllers": diagnostic_config["controllers"],
        })

    env_config["partition"] = validation["partition"]

    torch.set_num_threads(
        experiment["training"]["torch_threads"]
    )

    model_path = run_dir / "final_model.zip"

    model = PPO.load(
        str(model_path),
        device="cpu"
    )

    initial_model = PPO.load(
        str(run_dir / "initial_model.zip"),
        device="cpu"
    )

    evaluation_id = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")

    evaluation_folder = (
        "diagnostic_evaluation"
        if diagnostic_config is not None
        else "evaluation"
    )

    output_dir = (
        run_dir / evaluation_folder / evaluation_id
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )
    
    if diagnostic_config is not None:
        save_json(
            output_dir / "diagnostic_config.json",
            diagnostic_config,
        )

   

    save_json(
        output_dir / "provenance.json",
        {
            "evaluation_id": evaluation_id,
            "training_run": run_dir.name,
            "training_commit": training_provenance[
                "git_commit"
            ],
            "evaluation_commit": (
                subprocess.check_output(
                    ["git", "rev-parse", "HEAD"],
                    cwd=root,
                    text=True
                ).strip()
            ),
            "git_status": (
                subprocess.check_output(
                    ["git", "status", "--short"],
                    cwd=root,
                    text=True
                ).strip()
            ),
            "checkpoint_sha256": sha256(model_path),
            "initial_checkpoint_sha256": sha256(
                run_dir / "initial_model.zip"
            ),
            "validation_config": validation
        }
    )

    save_json(
        output_dir / "status.json",
        {"status": "started"}
    )

    env = None
    episode_rows = []
    step_rows = []

    start = time.perf_counter()

    try:
        env = GlucoseControlEnv(env_config)

        if env.observation_space != model.observation_space:
            raise ValueError(
                "Model observation space mismatch"
            )

        if env.action_space != model.action_space:
            raise ValueError(
                "Model action space mismatch"
            )
        if diagnostic_config is not None:
            if set(env.patients) != set(
                diagnostic_config["patients"]
            ):
                raise ValueError(
                    "Unexpected diagnostic patient population"
                )
        for controller_name in validation["controllers"]:

            for patient_index, patient_name in enumerate(
                env.patients
            ):

                for episode_seed in validation["episode_seeds"]:

                    random_seed = derive_random_seed(
                        validation["random_policy_seed"],
                        patient_index,
                        episode_seed
                    )

                    controller = build_controller(
                        controller_name,
                        model,
                        initial_model,
                        random_seed
                    )

                    metrics, trajectory = run_episode(
                        env=env,
                        controller=controller,
                        patient_name=patient_name,
                        episode_seed=episode_seed,
                        gymnasium_seed=validation[
                            "gymnasium_seed"
                        ]
                    )

                    metrics["controller"] = controller_name

                    metrics["random_policy_seed"] = (
                        random_seed
                        if controller_name == "random"
                        else None
                    )

                    episode_rows.append(metrics)

                    for row in trajectory:
                        row["controller"] = controller_name

                    step_rows.extend(trajectory)

                    print(
                        f"{controller_name}, "
                        f"{patient_name}, "
                        f"seed={episode_seed}, "
                        f"TBR={metrics['tbr_70_pct']:.2f}%, "
                        f"TIR={metrics['tir_pct']:.2f}%, "
                        f"completion="
                        f"{metrics['completion_pct']:.1f}%"
                    )

        save_csv(
            output_dir / "episodes.csv",
            episode_rows
        )

        save_csv(
            output_dir / "steps.csv",
            step_rows
        )

        summary = {
            "evaluation_id": evaluation_id,
            "training_run": run_dir.name,
            "partition": validation["partition"],
            "patients": len(env.patients),
            "episodes": len(episode_rows),
            "decisions": len(step_rows),
            "runtime_seconds": (
                time.perf_counter() - start
            )
        }

        save_json(
            output_dir / "summary.json",
            summary
        )

        save_json(
            output_dir / "status.json",
            {"status": "completed"}
        )

        print("\nEvaluation summary")
        print(json.dumps(summary, indent=4))
        print("\nSaved to:", output_dir)

    except BaseException as error:

        if episode_rows:
            save_csv(
                output_dir / "partial_episodes.csv",
                episode_rows
            )

        if step_rows:
            save_csv(
                output_dir / "partial_steps.csv",
                step_rows
            )

        save_json(
            output_dir / "status.json",
            {
                "status": "failed_or_interrupted",
                "error_type": type(error).__name__,
                "error": str(error)
            }
        )

        raise

    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
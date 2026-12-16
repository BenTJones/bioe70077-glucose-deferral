import argparse
import copy
import json
from datetime import datetime, timezone
from statistics import NormalDist
import numpy as np
import pandas as pd
import torch
from scripts.train_glucose import (
    root,
    load_json,
    save_json,
    load_experiment,
    build_model,
    collect_provenance,
    sha256,
)
from src.envs.simglucose_env import GlucoseControlEnv

def candidate_configs(spec):
    base = load_json(
        root / spec["base_training_config"]
    )

    candidates = {}

    for name, architecture in (
        ("R0", "mlp"),
        ("R1", "lstm_history"),
    ):
        config = copy.deepcopy(base)

        config["experiment_id"] = spec["experiment_id"]
        config["run_name"] = name

        config["environment_overrides"][
            "training_patient"
        ] = spec["training_patient"]

        training = config["training"]
        training["seed"] = spec["training_seed"]

        training["total_timesteps"] = (
            spec["total_timesteps"]
        )

        policy = training["policy"]

        policy["architecture"] = architecture
        policy.pop("lstm", None)

        if architecture == "lstm_history":
            policy["lstm"] = copy.deepcopy(
                spec["lstm"]
            )

        config["validation"] = {
            "partition": "validation",
            "episode_seeds": spec["validation"][
                "episode_seeds"
            ],
            "gymnasium_seed": spec["validation"][
                "gymnasium_seed"
            ],
            "random_policy_seed": spec["validation"][
                "random_policy_seed"
            ],
            "controllers": [
                "ppo",
                "initial_ppo",
                "random",
                "reference",
            ],
        }

        config["output_directory"] = (
            f"{spec['output_directory']}/{name}"
        )

        if (
            training["total_timesteps"]
            % training["ppo"]["n_steps"] != 0
        ):
            raise ValueError(
                "Budget must contain complete PPO rollouts"
            )

        candidates[name] = config

    return candidates


def candidate_path(name):
    return root / f"configs/exp_7b_{name.lower()}.json"


def prepare(spec):
    candidates = candidate_configs(spec)

    for name, config in candidates.items():
        path = candidate_path(name)

        if path.exists() and load_json(path) != config:
            raise RuntimeError(
                f"Conflicting configuration: {path}"
            )

    for name, config in candidates.items():
        path = candidate_path(name)

        if not path.exists():
            save_json(path, config)

        load_experiment(path)

        print("Verified:", path)


def verified_candidates(spec):
    for name, expected in candidate_configs(spec).items():
        path = candidate_path(name)

        if load_json(path) != expected:
            raise RuntimeError(
                f"Configuration differs from specification: {path}"
            )

        experiment, env_config, env_path = (
            load_experiment(path)
        )

        yield name, path, experiment, env_config, env_path


def preflight(spec, spec_path):
    records = []
    source_configs = {}

    for (
        name,
        path,
        experiment,
        env_config,
        env_path,
    ) in verified_candidates(spec):

        training = experiment["training"]

        torch.set_num_threads(
            training["torch_threads"]
        )

        env = GlucoseControlEnv(env_config)

        try:
            if env.patients != (
                spec["training_patient"],
            ):
                raise RuntimeError(
                    "Incorrect training-patient restriction"
                )

            model = build_model(env, training)

            rate0 = training["policy"].get(
                "initial_action_rate"
            )

            if rate0 is not None:
                a0 = float(
                    env.action_mapping.from_rate(rate0)[0]
                )

                with torch.no_grad():
                    model.policy.action_net.bias.fill_(a0)

            for episode_seed in spec[
                "preflight_episode_seeds"
            ]:
                observation, _ = env.reset(
                    seed=spec["training_seed"],
                    options={
                        "patient_name": spec["training_patient"],
                        "episode_seed": episode_seed,
                    },
                )

                tensor, _ = model.policy.obs_to_tensor(
                    observation
                )

                with torch.no_grad():
                    distribution = (
                        model.policy.get_distribution(tensor)
                        .distribution
                    )

                mean = float(distribution.mean.item())
                std = float(distribution.stddev.item())

                if (
                    not np.isfinite([mean, std]).all()
                    or std <= 0
                ):
                    raise RuntimeError(
                        "Invalid initial policy distribution"
                    )

                normal = NormalDist(mu=mean, sigma=std)

                action, _ = model.predict(
                    observation,
                    deterministic=True,
                )

                records.append({
                    "candidate": name,
                    "patient_name": spec["training_patient"],
                    "episode_seed": episode_seed,
                    "normalised_mean": mean,
                    "normalised_std": std,
                    "deterministic_action": float(
                        np.asarray(action).item()
                    ),
                    "clipped_q05": float(np.clip(
                        normal.inv_cdf(0.05), -1, 1
                    )),
                    "clipped_q50": float(np.clip(
                        normal.inv_cdf(0.50), -1, 1
                    )),
                    "clipped_q95": float(np.clip(
                        normal.inv_cdf(0.95), -1, 1
                    )),
                    "lower_boundary_probability": (
                        normal.cdf(-1)
                    ),
                    "upper_boundary_probability": (
                        1 - normal.cdf(1)
                    ),
                    "policy_parameters": sum(
                        p.numel()
                        for p in model.policy.parameters()
                        if p.requires_grad
                    ),
                })

            source_configs[name] = {
                "path": str(path.relative_to(root)),
                "sha256": sha256(path),
                "provenance": collect_provenance(
                    path, env_path, env_config
                ),
            }

        finally:
            env.close()

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    output = (
        root / "results/processed/EXP-7B/preflight"
        / run_id
    )

    output.mkdir(parents=True, exist_ok=False)

    frame = pd.DataFrame(records)

    frame.to_csv(
        output / "initial_exploration.csv",
        index=False,
    )

    save_json(
        output / "provenance.json",
        {
            "experiment_id": spec["experiment_id"],
            "specification_sha256": sha256(spec_path),
            "source_configs": source_configs,
            "output_sha256": sha256(
                output / "initial_exploration.csv"
            ),
            "training_transitions": 0,
        },
    )

    print(frame.to_string(index=False))
    print("Saved:", output.relative_to(root))


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", required=True)

    parser.add_argument(
        "--stage",
        choices=["prepare", "preflight"],
        required=True,
    )

    args = parser.parse_args()

    path = root / args.config
    spec = load_json(path)

    if args.stage == "prepare":
        prepare(spec)
    else:
        preflight(spec, path)


if __name__ == "__main__":
    main()
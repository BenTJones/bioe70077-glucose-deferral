import argparse
import copy
import math
from scripts.train_glucose import (
    root,
    load_json,
    save_json,
    load_experiment,
)
from src.envs.action_transform import ActionTransform


def build_configs(spec):

    source = load_json(root / spec["source_spec"])

    if source["experiment_id"] != "EXP-7D":
        raise ValueError("Incorrect source experiment")

    if spec["training_seeds"] != sorted(
        source["training_seeds"]
    )[:3]:
        raise ValueError("Unexpected seed selection")

    expected_variants = {
        "F1": {"maximum": 0.1, "curvature": 4.0},
        "F2": {"maximum": 0.3, "curvature": 0.0},
        "F3": {"maximum": 0.3, "curvature": 4.0},
    }

    if spec["variants"] != expected_variants:
        raise ValueError("Unexpected factorial design")

    candidates = {}

    for seed in spec["training_seeds"]:

        path = (
            root / source["config_directory"]
            / f"LSTM_{seed}.json"
        )

        base, env, _ = load_experiment(path)

        training = base["training"]
        policy = training["policy"]

        if (
            base["experiment_id"] != "EXP-7D"
            or training["seed"] != seed
            or training["total_timesteps"] != 251904
            or training["ppo"]["gae_lambda"] != 0.95
            or policy["architecture"] != "lstm_history"
            or policy["log_std_init"] != -1.0
            or policy["initial_action_rate"] is not None
        ):
            raise RuntimeError("Unexpected control configuration")

        if (
            env["learned_action_min"] != 0.0
            or env["learned_action_max"] != 0.1
            or env.get("learned_action_curvature", 0.0) != 0.0
            or env.get("training_patient") is not None
            or env["partition"] != "train"
        ):
            raise RuntimeError("Unexpected control environment")

        original = ActionTransform(
            env["learned_action_min"],
            env["learned_action_max"],
        )

        target_rate = original.to_rate(0.0)

        target_sd = (
            original.derivative(0.0)
            * math.exp(policy["log_std_init"])
        )

        for variant, settings in spec["variants"].items():

            transform = ActionTransform(
                minimum=original.minimum,
                maximum=settings["maximum"],
                curvature=settings["curvature"],
            )

            calibration = transform.match_initialisation(
                target_rate, target_sd
            )

            name = f"{variant}_LSTM_{seed}"

            config = copy.deepcopy(base)

            config["experiment_id"] = spec["experiment_id"]
            config["run_name"] = name

            config["output_directory"] = (
                f"{spec['output_directory']}/{name}"
            )

            config["environment_overrides"].update({
                "learned_action_max": transform.maximum,
                "learned_action_curvature": transform.curvature,
            })

            config["training"]["policy"].update({
                "initial_action_rate": calibration[
                    "initial_action_rate"
                ],
                "log_std_init": calibration["log_std_init"],
            })

            candidates[name] = config

    return candidates


def prepare(spec):

    candidates = build_configs(spec)

    directory = root / spec["config_directory"]
    directory.mkdir(parents=True, exist_ok=True)

    for name, config in candidates.items():
        path = directory / f"{name}.json"

        if path.exists() and load_json(path) != config:
            raise RuntimeError(f"Conflicting config: {path}")

    for name, config in candidates.items():
        path = directory / f"{name}.json"

        if not path.exists():
            save_json(path, config)

        _, env_config, _ = load_experiment(path)

        if env_config["partition"] != "train":
            raise RuntimeError("Invalid training partition")

        print("Verified:", path.relative_to(root))

        print(
            "Maximum:", env_config["learned_action_max"],
            "Curvature:", env_config["learned_action_curvature"],
            "Log std:", config["training"]["policy"]["log_std_init"],
        )

    print("Configurations:", len(candidates))

    print(
        "Total transitions:",
        sum(
            c["training"]["total_timesteps"]
            for c in candidates.values()
        ),
    )


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)

    args = parser.parse_args()

    prepare(load_json(root / args.config))


if __name__ == "__main__":
    main()
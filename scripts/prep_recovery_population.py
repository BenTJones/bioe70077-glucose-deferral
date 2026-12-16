import argparse
import copy

from scripts.train_glucose import (
    root,
    load_json,
    save_json,
    load_experiment,
)


def comparable_config(config):
    config = copy.deepcopy(config)

    config.pop("run_name")
    config.pop("output_directory")

    training = config["training"]
    training.pop("seed")

    policy = training["policy"]
    policy.pop("architecture")
    policy.pop("lstm", None)

    return config


def build_population_configs(spec):
    seeds = spec["training_seeds"]

    if (
        not seeds
        or len(seeds) != len(set(seeds))
        or any(type(seed) is not int for seed in seeds)
    ):
        raise ValueError("Invalid training seeds")

    bases = {
        name: load_json(root / path)
        for name, path in spec["base_configs"].items()
    }

    if set(bases) != {"MLP", "LSTM"}:
        raise ValueError("Expected MLP and LSTM bases")

    candidates = {}

    for architecture, base in bases.items():

        expected_architecture = (
            "mlp"
            if architecture == "MLP"
            else "lstm_history"
        )

        if base["training"]["policy"]["architecture"] != (
            expected_architecture
        ):
            raise ValueError("Incorrect base architecture")

        if base["experiment_id"] != "EXP-7B":
            raise ValueError("Incorrect source experiment")

        for seed in seeds:

            name = f"{architecture}_{seed}"

            config = copy.deepcopy(base)

            config["experiment_id"] = spec["experiment_id"]
            config["run_name"] = name

            config["environment_overrides"].pop(
                "training_patient"
            )

            config["training"]["seed"] = seed

            config["training"]["total_timesteps"] = (
                spec["total_timesteps"]
            )

            config["validation"] = copy.deepcopy(
                spec["validation"]
            )

            config["output_directory"] = (
                f"{spec['output_directory']}/{name}"
            )

            training = config["training"]

            if training["total_timesteps"] % (
                training["ppo"]["n_steps"]
            ):
                raise ValueError(
                    "Incomplete PPO rollout budget"
                )

            candidates[name] = config

    reference = comparable_config(
        next(iter(candidates.values()))
    )

    for config in candidates.values():
        if comparable_config(config) != reference:
            raise RuntimeError(
                "Unmatched experimental configuration"
            )

    return candidates


def prepare(spec):
    candidates = build_population_configs(spec)

    directory = root / spec["config_directory"]

    directory.mkdir(parents=True, exist_ok=True)

    for name, config in candidates.items():
        path = directory / f"{name}.json"

        if path.exists() and load_json(path) != config:
            raise RuntimeError(
                f"Conflicting configuration: {path}"
            )

    for name, config in candidates.items():
        path = directory / f"{name}.json"

        if not path.exists():
            save_json(path, config)

        _, env_config, _ = load_experiment(path)

        if env_config["partition"] != "train":
            raise RuntimeError("Invalid training partition")

        if env_config.get("training_patient") is not None:
            raise RuntimeError(
                "Unexpected single-patient restriction"
            )

        manifest = load_json(
            root / env_config["patient_manifest"]
        )

        train = manifest["train"]
        validation = manifest["validation"]

        test = [
            patient
            for cohort in manifest["test"].values()
            for patient in cohort
        ]

        if set(train) != set(spec["training_patients"]):
            raise RuntimeError("Training population mismatch")

        if len(train) != len(set(train)):
            raise RuntimeError("Duplicate training patients")

        if set(train) & (set(validation) | set(test)):
            raise RuntimeError("Patient leakage")

        if set(validation) & set(test):
            raise RuntimeError("Validation/test overlap")

        print("Verified:", path.relative_to(root))

    print("Configurations:", len(candidates))
    print(
        "Total transitions:",
        len(candidates) * spec["total_timesteps"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)

    args = parser.parse_args()

    prepare(load_json(root / args.config))


if __name__ == "__main__":
    main()
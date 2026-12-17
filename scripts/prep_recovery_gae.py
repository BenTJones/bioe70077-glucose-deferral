import argparse
import copy
from scripts.train_glucose import (
    root,
    load_json,
    save_json,
    load_experiment,
)

def build_configs(spec):

    source = load_json(root / spec["source_spec"])

    if source["experiment_id"] != "EXP-7D":
        raise ValueError("Incorrect source experiment")

    if spec["training_seeds"] != sorted(
        source["training_seeds"]
    )[:3]:
        raise ValueError("Unexpected recovery seed selection")

    if spec["gae_lambda"] != 0.97:
        raise ValueError("Unexpected GAE candidate")

    candidates = {}

    for seed in spec["training_seeds"]:

        name = f"LSTM_{seed}"

        base_path = (
            root / source["config_directory"]
            / f"{name}.json"
        )

        base = load_json(base_path)

        training = base["training"]

        if training["seed"] != seed:
            raise ValueError("Incorrect training seed")

        if training["total_timesteps"] != 251904:
            raise ValueError("Incorrect training budget")

        if training["policy"]["architecture"] != "lstm_history":
            raise ValueError("Incorrect policy architecture")

        if training["ppo"]["gae_lambda"] != 0.95:
            raise ValueError("Incorrect control lambda")

        config = copy.deepcopy(base)

        config["experiment_id"] = spec["experiment_id"]

        config["output_directory"] = (
            f"{spec['output_directory']}/{name}"
        )

        config["training"]["ppo"]["gae_lambda"] = (
            spec["gae_lambda"]
        )

        candidates[name] = config

    return candidates


def prepare(spec):

    candidates = build_configs(spec)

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
            raise RuntimeError("Unexpected patient restriction")

        print("Verified:", path.relative_to(root))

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
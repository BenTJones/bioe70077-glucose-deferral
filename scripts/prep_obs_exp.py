import copy
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    ROOT
    / "results/raw/EXP-0/reward_terminal_A"
    / "20261211T194825882625Z"
    / "experiment_config.json"
)

def main():
    base = json.loads(
        SOURCE.read_text(encoding="utf-8")
    )

    if base["training"]["seed"] != 101:
        raise ValueError("Unexpected source seed")

    if base["training"]["total_timesteps"] != 250000:
        raise ValueError("Unexpected source budget")

    if (
        base["environment_overrides"]["reward"]
        != "negative_risk_terminal"
    ):
        raise ValueError("Unexpected source reward")

    if (
        base["training"]["policy"].get(
            "initial_action_rate"
        ) is not None
    ):
        raise ValueError("Unexpected actor initialisation")

    jobs = [
        ("v1", 201),
        ("v2", 101),
        ("v2", 201),
    ]

    for version, seed in jobs:
        config = copy.deepcopy(base)

        name = f"observation_{version}_seed_{seed}"

        config["run_name"] = name
        config["training"]["seed"] = seed

        config["output_directory"] = (
            f"results/raw/EXP-0/{name}"
        )

        config["environment_overrides"].update({
            "history_steps": (
                20 if version == "v1" else 40
            ),
            "insulin_history_scale": (
                1.0 if version == "v1" else 0.05
            ),
            "include_clock": version == "v2",
        })

        path = (
            ROOT
            / "configs"
            / f"exp_0_{name}.json"
        )

        if path.exists():
            raise FileExistsError(path)

        path.write_text(
            json.dumps(config, indent=4) + "\n",
            encoding="utf-8",
        )

        print(f"Created: {path}")


if __name__ == "__main__":
    main()
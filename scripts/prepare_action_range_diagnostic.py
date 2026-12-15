import copy
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MEMBERS = [
    "E01_M01",
    "E02_M01",
    "E03_M01",
]


def main():
    output = ROOT / "configs/exp_5b_action_range"

    if output.exists():
        raise FileExistsError(output)

    configs = []

    for member in MEMBERS:
        source = (
            ROOT
            / "configs/exp_1_members"
            / f"{member}.json"
        )

        original = json.loads(
            source.read_text(encoding="utf-8")
        )

        env = json.loads(
            (ROOT / original["environment_config"])
            .read_text(encoding="utf-8")
        )
        env.update(original["environment_overrides"])

        assert env["partition"] == "train"
        assert env["learned_action_min"] == 0.0
        assert env["learned_action_max"] == 0.1
        assert env["history_steps"] == 20

        assert original["training"]["policy"][
            "log_std_init"
        ] == -1.0

        assert original["training"]["policy"][
            "initial_action_rate"
        ] is None

        assert original["validation"][
            "partition"
        ] == "validation"

        config = copy.deepcopy(original)

        seed = config["training"]["seed"]

        config["experiment_id"] = "EXP-5B"
        config["run_name"] = f"range_03_seed_{seed}"

        config["environment_overrides"][
            "learned_action_max"
        ] = 0.3

        config["training"]["policy"][
            "log_std_init"
        ] = -2.3

        config["output_directory"] = (
            f"results/raw/EXP-5B/seed_{seed}"
        )

        configs.append((seed, config))

    output.mkdir(parents=True, exist_ok=False)

    for seed, config in configs:
        path = output / f"seed_{seed}.json"

        with path.open("x", encoding="utf-8") as f:
            json.dump(config, f, indent=4)
            f.write("\n")

        print("Created:", path.relative_to(ROOT))

    print("Prepared", len(configs), "diagnostic runs")


if __name__ == "__main__":
    main()
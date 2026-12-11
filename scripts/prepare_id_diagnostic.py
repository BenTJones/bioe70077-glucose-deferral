import json
from pathlib import Path

import pandas as pd


root = Path(__file__).resolve().parents[1]

runs = {
    "negative_risk_250k": (
        "results/raw/EXP-0/glucose_negative_risk/"
        "20261211T010537510107Z"
    ),
    "negative_risk_2m": (
        "results/raw/EXP-0/glucose_negative_risk/"
        "20261211T105820225576Z"
    ),
    "corrected_reward_A": (
        "results/raw/EXP-0/reward_terminal_A/"
        "20261211T194825882625Z"
    ),
}

patients = [
    "adult#001",
    "adult#002",
    "adult#006",
    "adult#007",
    "adult#009",
    "adult#010",
]


def main():
    used_seeds = set()
    audit = {}

    for name, relative_path in runs.items():
        run_dir = root / relative_path

        monitor_path = run_dir / "training.monitor.csv"

        df = pd.read_csv(monitor_path, skiprows=1)

        if df["episode_seed"].isna().any():
            raise ValueError(f"Missing episode seeds: {name}")

        seeds = set(df["episode_seed"].astype(int))

        if not seeds.issubset(range(100000, 110000)):
            raise ValueError(f"Unexpected training seeds: {name}")

        used_seeds.update(seeds)

        audit[name] = {
            "recorded_episodes": len(df),
            "unique_episode_seeds": len(seeds),
            "short_episodes": int((df["l"] < 480).sum()),
        }

    candidates = sorted(
        set(range(100000, 110000)) - used_seeds
    )

    if len(candidates) < 10:
        raise RuntimeError("Insufficient unused scenario seeds")

    selected = candidates[:10]

    config = {
        "experiment_id": "EXP-0-ID",
        "purpose": "Within-training-population diagnostic",
        "partition": "train",
        "patients": patients,
        "episode_seeds": selected,
        "gymnasium_seed": 42,
        "random_policy_seed": 9101,
        "selection_rule": (
            "First ten training-bank seeds absent from "
            "all three completed-episode training monitors"
        ),
        "excluded_unique_seeds": len(used_seeds),
        "available_candidate_seeds": len(candidates),
        "training_monitor_audit": audit,
        "runs": runs,
        "controllers": [
            "ppo",
            "initial_ppo",
            "random",
            "reference",
            "zero",
        ],
    }

    path = root / "configs/exp_0_id_diagnostic.json"

    if path.exists():
        raise FileExistsError(
            f"Diagnostic configuration already exists: {path}"
        )

    path.write_text(
        json.dumps(config, indent=4) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(config, indent=4))
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
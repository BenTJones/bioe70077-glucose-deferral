import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    ("v1", 101): (
        "results/raw/EXP-0/reward_terminal_A/"
        "20261211T194825882625Z"
    ),
    ("v1", 201): (
        "results/raw/EXP-0/observation_v1_seed_201/"
        "20261212T132900174889Z"
    ),
    ("v2", 101): (
        "results/raw/EXP-0/observation_v2_seed_101/"
        "20261212T132928503506Z"
    ),
    ("v2", 201): (
        "results/raw/EXP-0/observation_v2_seed_201/"
        "20261212T132940673232Z"
    ),
}

METRICS = [
    "tir_pct",
    "tbr_70_pct",
    "tbr_54_pct",
    "tar_180_pct",
    "tar_250_pct",
    "mean_insulin_rate",
    "cumulative_reward",
    "completion_pct",
    "terminated",
]

EXPECTED_PATIENTS = {
    "adult#004",
    "adult#005",
}

EXPECTED_SEEDS = set(range(200000, 200010))


def load_run(version, seed, relative_path):
    run_dir = ROOT / relative_path

    paths = sorted(
        (run_dir / "evaluation").glob("*/episodes.csv")
    )

    if not paths:
        raise FileNotFoundError(
            f"No evaluation for {version}, seed {seed}"
        )

    path = paths[-1]

    status = json.loads(
        (path.parent / "status.json").read_text(
            encoding="utf-8"
        )
    )

    if status["status"] != "completed":
        raise ValueError(f"Incomplete evaluation: {path}")

    df = pd.read_csv(path)

    if len(df) != 100:
        raise ValueError(f"Unexpected episode count: {path}")

    expected_pairs = {
        (patient, scenario)
        for patient in EXPECTED_PATIENTS
        for scenario in EXPECTED_SEEDS
    }

    expected_controllers = {
        "ppo",
        "initial_ppo",
        "random",
        "reference",
        "zero",
    }

    if set(df["controller"]) != expected_controllers:
        raise ValueError("Unexpected controllers")

    for controller, group in df.groupby("controller"):
        pairs = set(zip(
            group["patient_name"],
            group["episode_seed"],
        ))

        if pairs != expected_pairs:
            raise ValueError(
                f"Pairing mismatch: {controller}"
            )

        if len(group) != len(expected_pairs):
            raise ValueError("Duplicate evaluation episodes")

    if not set(METRICS).issubset(df.columns):
        raise ValueError("Missing evaluation metrics")

    df["observation"] = version
    df["training_seed"] = seed
    df["training_run"] = run_dir.name
    df["evaluation_id"] = path.parent.name

    print(f"Loaded {version}, seed {seed}: {path}")

    return df


def main():
    frames = []

    for (version, seed), path in RUNS.items():
        frames.append(load_run(version, seed, path))

    combined = pd.concat(frames, ignore_index=True)

    ppo = combined[
        combined["controller"] == "ppo"
    ].copy()

    patient_means = ppo.groupby([
        "observation",
        "training_seed",
        "patient_name",
    ])[METRICS].mean()

    seed_means = patient_means.groupby([
        "observation",
        "training_seed",
    ]).mean()

    representation_means = seed_means.groupby(
        "observation"
    ).mean()

    paired_differences = (
        seed_means.loc["v2"]
        - seed_means.loc["v1"]
    )

    difference = (
        representation_means.loc["v2"]
        - representation_means.loc["v1"]
    )

    print("\nPATIENT-LEVEL PPO RESULTS")
    print(patient_means.round(4).to_string())

    print("\nTRAINING-SEED RESULTS")
    print(seed_means.round(4).to_string())

    print("\nREPRESENTATION MEANS")
    print(representation_means.round(4).to_string())

    print("\nMATCHED-SEED DIFFERENCES: V2 MINUS V1")
    print(paired_differences.round(4).to_string())

    print("\nMEAN DIFFERENCES: V2 MINUS V1")
    print(difference.round(4).to_string())

    v2 = ppo[ppo["observation"] == "v2"]

    checks = {
        "lower_mean_tbr70": bool(
            difference["tbr_70_pct"] < 0
        ),
        "lower_tbr70_both_seeds": bool(
            (paired_differences["tbr_70_pct"] < 0).all()
        ),
        "tir_loss_at_most_5pp": bool(
            difference["tir_pct"] >= -5.0
        ),
        "no_increase_mean_tbr54": bool(
            difference["tbr_54_pct"] <= 0
        ),
        "no_v2_validation_terminations": bool(
            v2["terminated"].sum() == 0
        ),
    }

    selected = "v2" if all(checks.values()) else "v1"

    decision = {
        "criteria": checks,
        "rule_based_selection": selected,
        "tar250_difference_pp": float(
            difference["tar_250_pct"]
        ),
        "training_seeds": [101, 201],
        "total_evaluation_episodes": len(combined),
        "trained_ppo_episodes": len(ppo),
    }

    print("\nPREDECLARED SELECTION RULE")
    print(json.dumps(decision, indent=4))

    output = ROOT / "results/processed/EXP-0-OBS"
    output.mkdir(parents=True, exist_ok=True)

    combined.to_csv(
        output / "combined_episodes.csv",
        index=False,
    )

    patient_means.to_csv(output / "patient_means.csv")
    seed_means.to_csv(output / "seed_means.csv")

    representation_means.to_csv(
        output / "representation_means.csv"
    )

    paired_differences.to_csv(
        output / "paired_seed_differences.csv"
    )

    (output / "selection.json").write_text(
        json.dumps(decision, indent=4) + "\n",
        encoding="utf-8",
    )

    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
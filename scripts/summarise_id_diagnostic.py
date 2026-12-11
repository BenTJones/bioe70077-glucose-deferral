import json
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parents[1]

metrics = [
    "tir_pct",
    "tbr_70_pct",
    "tbr_54_pct",
    "tar_180_pct",
    "tar_250_pct",
    "mean_insulin_rate",
    "completion_pct",
    "terminated",
]


def main():
    config_path = root / "configs/exp_0_id_diagnostic.json"
    config = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    results = []

    expected_pairs = {
        (patient, seed)
        for patient in config["patients"]
        for seed in config["episode_seeds"]
    }

    for name, relative_path in config["runs"].items():
        run_dir = root / relative_path
        paths = sorted(
            (run_dir / "diagnostic_evaluation")
            .glob("*/episodes.csv")
        )

        if not paths:
            raise FileNotFoundError(
                f"No diagnostic results for {name}"
            )

        path = paths[-1]
        df = pd.read_csv(path)

        status = json.loads(
            (path.parent / "status.json").read_text()
        )

        print(f"\nRun status: {status}")
        print(f"Source: {path}")

        expected_rows = (
            len(expected_pairs)
            * len(config["controllers"])
        )

        if len(df) != expected_rows:
            raise ValueError(
                f"{name}: unexpected episode count"
            )

        if set(df["controller"]) != set(
            config["controllers"]
        ):
            raise ValueError(
                f"{name}: unexpected controller set"
            )

        for controller, group in df.groupby("controller"):
            actual_pairs = set(
                zip(
                    group["patient_name"],
                    group["episode_seed"],
                )
            )

            if actual_pairs != expected_pairs:
                raise ValueError(
                    f"{name}/{controller}: pairing mismatch"
                )

            if len(group) != len(expected_pairs):
                raise ValueError(
                    f"{name}/{controller}: duplicate episodes"
                )

        df["model"] = name
        df["evaluation_id"] = path.parent.name
        results.append(df)

    combined = pd.concat(results, ignore_index=True)

    patient_means = combined.groupby(
        ["model", "controller", "patient_name"]
    )[metrics].mean()

    pooled_means = combined.groupby(
        ["model", "controller"]
    )[metrics].mean()

    print("\nPATIENT-LEVEL RESULTS")
    print(patient_means.round(4).to_string())

    print("\nPOOLED RESULTS")
    print(pooled_means.round(4).to_string())

    print("\nTRAINED PPO ONLY")
    print(
        patient_means.xs(
            "ppo", level="controller"
        ).round(4).to_string()
    )

    output = root / "results/processed/EXP-0-ID"
    output.mkdir(parents=True, exist_ok=True)
    patient_means.to_csv(output / "patient_means.csv")
    pooled_means.to_csv(output / "pooled_means.csv")
    combined.to_csv(
        output / "combined_episodes.csv",
        index=False,
    )

    print(f"\nSaved aggregates to {output}")


if __name__ == "__main__":
    main()
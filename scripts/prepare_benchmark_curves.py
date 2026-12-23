"""Register existing Pendulum training curves for publication."""

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from scripts.publication_utils import (
    ROOT,
    check,
    load_publication,
    relative,
    sha256,
)


OUTPUT = (
    ROOT
    / "results/processed/PUBLICATION/manifests"
    / "benchmark_curves.json"
)

SEEDS = (101, 201, 301)


def main():
    config, manifest = load_publication()

    check(
        not OUTPUT.exists(),
        f"Registry already exists: {OUTPUT}",
    )

    directory = ROOT / config["sources"]["benchmark"]

    records = []

    for seed in SEEDS:
        path = (
            directory
            / "analysis"
            / f"training_seed_{seed}.csv"
        )

        check(
            path.is_file(),
            f"Missing benchmark curve: {path}",
        )

        frame = pd.read_csv(path)

        required = {
            "r",
            "l",
            "completed_episode_steps",
            "rolling_return",
        }

        check(
            required.issubset(frame.columns),
            f"Unexpected schema: {path}",
        )

        check(
            len(frame) == 512,
            f"Unexpected episode count: {path}",
        )

        check(
            frame["l"].eq(200).all(),
            f"Unexpected episode length: {path}",
        )

        check(
            frame["completed_episode_steps"].tolist()
            == list(range(200, 102401, 200)),
            f"Unexpected training steps: {path}",
        )

        expected = frame["r"].rolling(100).mean()

        check(
            np.allclose(
                frame["rolling_return"],
                expected,
                equal_nan=True,
            ),
            f"Rolling return mismatch: {path}",
        )

        record = {
            "seed": seed,
            "path": relative(path),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            "rows": len(frame),
        }

        records.append(record)

        print(
            f"Seed {seed}:",
            f"episodes={len(frame)}",
            f"sha256={record['sha256']}",
        )

    registry = {
        "experiment_id": config["experiment_id"],
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "description": (
            "Supplementary registration of existing "
            "Pendulum training curves."
        ),
        "files": records,
    }

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT.open("x", encoding="utf-8") as file:
        json.dump(registry, file, indent=4)
        file.write("\n")

    print("\nSaved:", relative(OUTPUT))
    print("Registry SHA256:", sha256(OUTPUT))

    print("\nBENCHMARK CURVE REGISTRATION COMPLETE")


if __name__ == "__main__":
    main()
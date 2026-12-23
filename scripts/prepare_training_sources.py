"""Register the original ensemble training logs for publication."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from scripts.publication_utils import (
    ROOT,
    check,
    git_output,
    load_publication,
    relative,
    sha256,
)


OUTPUT = (
    ROOT
    / "results/processed/PUBLICATION/manifests"
    / "training_sources.json"
)

REQUIRED_COLUMNS = {
    "time/total_timesteps",
    "rollout/ep_rew_mean",
    "rollout/ep_len_mean",
    "train/explained_variance",
    "train/value_loss",
    "train/approx_kl",
    "train/std",
}


def main():
    config, _ = load_publication()

    expected = {
        f"{ensemble}_M{member:02d}"
        for ensemble in config["design"]["ensemble_ids"]
        for member in range(1, 6)
    }

    records = {}

    paths = sorted(
        (ROOT / "results/raw/EXP-1").rglob("progress.csv")
    )

    for path in paths:
        policy = path.parent.parent.parent.name

        check(
            re.fullmatch(r"E\d{2}_M\d{2}", policy),
            f"Unexpected policy path: {path}",
        )

        check(
            policy not in records,
            f"Duplicate policy: {policy}",
        )

        frame = pd.read_csv(path)

        check(
            REQUIRED_COLUMNS.issubset(frame.columns),
            f"Missing columns: {path}",
        )

        check(
            len(frame) == 123,
            f"Unexpected row count: {path}",
        )

        steps = frame["time/total_timesteps"]

        check(
            steps.tolist()
            == [2048 * i for i in range(1, 124)],
            f"Unexpected training steps: {path}",
        )

        for column in REQUIRED_COLUMNS:
            values = frame[column]

            if column.startswith("train/"):
                values = values.iloc[1:]

            check(
                values.notna().all(),
                f"Missing values in {column}: {path}",
            )

        records[policy] = {
            "path": relative(path),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            "rows": len(frame),
            "final_logged_timestep": int(steps.iloc[-1]),
        }

    check(
        set(records) == expected,
        "Original ensemble membership mismatch",
    )

    manifest = {
        "experiment_id": "EXP-1",
        "purpose": "Publication training diagnostics",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_output("rev-parse", "HEAD"),
        "policies": records,
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    if OUTPUT.exists():
        existing = json.loads(
            OUTPUT.read_text(encoding="utf-8")
        )

        check(
            existing["policies"] == records,
            "Registered training sources have changed",
        )

        print("Existing training manifest verified")

    else:
        OUTPUT.write_text(
            json.dumps(manifest, indent=4),
            encoding="utf-8",
        )

        print(f"Saved: {relative(OUTPUT)}")

    print(f"Verified policies: {len(records)}")
    print(f"Total logged iterations: {sum(r['rows'] for r in records.values())}")
    print(f"Manifest SHA256: {sha256(OUTPUT)}")


if __name__ == "__main__":
    main()

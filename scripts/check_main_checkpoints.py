
"""Verify the main PPO ensemble checkpoint registry."""

import json
from collections import Counter
from datetime import datetime, timezone

from scripts.publication_utils import (
    ROOT,
    check,
    load_publication,
    sha256,
)


REGISTRY = (
    ROOT / "results/processed/EXP-1/checkpoint_index.json"
)

EXPECTED_SEEDS = set(range(1001, 1026))

EXPECTED_ENSEMBLES = {
    f"E{i:02d}" for i in range(1, 6)
}

EXPECTED_MEMBERS = {
    f"M{i:02d}" for i in range(1, 6)
}


def main():
    print("MAIN CHECKPOINT VERIFICATION\n")

    _, manifest = load_publication()

    registered = manifest["individual_files"][
        "ensemble_registry"
    ]

    check(
        sha256(REGISTRY) == registered["sha256"],
        "Checkpoint registry hash mismatch",
    )

    registry = json.loads(
        REGISTRY.read_text(encoding="utf-8")
    )

    check(
        registry["experiment_id"] == "EXP-1",
        "Unexpected checkpoint experiment",
    )

    members = registry["members"]

    check(
        len(members) == 25,
        "Expected exactly 25 policies",
    )

    seeds = [member["seed"] for member in members]

    check(
        set(seeds) == EXPECTED_SEEDS,
        "Unexpected training seed membership",
    )

    check(
        len(set(seeds)) == len(seeds),
        "Duplicate training seeds",
    )

    ensembles = Counter(
        member["ensemble_id"]
        for member in members
    )

    check(
        set(ensembles) == EXPECTED_ENSEMBLES,
        "Unexpected ensemble membership",
    )

    check(
        all(count == 5 for count in ensembles.values()),
        "Unequal ensemble sizes",
    )

    for ensemble in sorted(EXPECTED_ENSEMBLES):
        group = [
            member for member in members
            if member["ensemble_id"] == ensemble
        ]

        check(
            {
                member["member_id"]
                for member in group
            } == EXPECTED_MEMBERS,
            f"Unexpected members: {ensemble}",
        )

        check(
            sum(
                member["single_policy_baseline"]
                for member in group
            ) == 1,
            f"Incorrect baseline count: {ensemble}",
        )

    hashes = set()
    transitions = 0
    runtime_seconds = 0.0
    commits = set()
    verified = []

    for member in members:
        checkpoint = ROOT / member["checkpoint"]

        policy_id = (
            f"{member['ensemble_id']}_"
            f"{member['member_id']}"
        )

        check(
            checkpoint.is_file(),
            f"Missing checkpoint: {checkpoint}",
        )

        digest = sha256(checkpoint)

        check(
            digest == member["checkpoint_sha256"],
            f"Checkpoint hash mismatch: {policy_id}",
        )

        check(
            digest not in hashes,
            f"Duplicate checkpoint: {policy_id}",
        )

        hashes.add(digest)

        summary = member["training_summary"]

        check(
            summary["seed"] == member["seed"],
            f"Training seed mismatch: {policy_id}",
        )

        check(
            summary["requested_timesteps"] == 250000,
            f"Requested budget mismatch: {policy_id}",
        )

        check(
            summary["actual_timesteps"] == 251904,
            f"Actual budget mismatch: {policy_id}",
        )

        check(
            summary["training_runtime_seconds"] > 0,
            f"Invalid runtime: {policy_id}",
        )

        transitions += summary["actual_timesteps"]

        runtime_seconds += summary[
            "training_runtime_seconds"
        ]

        commits.add(member["training_commit"])

        verified.append(
            {
                "policy_id": policy_id,
                "seed": member["seed"],
                "checkpoint": member["checkpoint"],
                "sha256": digest,
                "transitions": summary["actual_timesteps"],
                "runtime_seconds": summary[
                    "training_runtime_seconds"
                ],
            }
        )

        print(f"PASS: {policy_id} | seed={member['seed']}")

    check(
        len(commits) == 1,
        "Main policies use different training revisions",
    )

    report = {
        "verified_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "registry_sha256": sha256(REGISTRY),
        "policies_verified": len(verified),
        "unique_checkpoint_hashes": len(hashes),
        "ensembles": dict(ensembles),
        "training_transitions": transitions,
        "training_runtime_seconds": runtime_seconds,
        "training_worker_hours": runtime_seconds / 3600,
        "training_commits": sorted(commits),
        "checkpoints": verified,
    }

    output = (
        ROOT
        / "results/processed/PUBLICATION"
        / "verification"
        / "main_checkpoint_verification.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\nMAIN TRAINING EXPENDITURE")
    print(f"Policies: {len(verified)}")
    print(f"Transitions: {transitions:,}")
    print(f"Worker-hours: {runtime_seconds / 3600:.6f}")

    print(f"\nSaved: {output.relative_to(ROOT)}")

    print("\nMAIN CHECKPOINT VERIFICATION COMPLETE")


if __name__ == "__main__":
    main()

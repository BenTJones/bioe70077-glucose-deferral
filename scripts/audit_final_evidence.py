"""Verify archived experimental evidence before computational freeze."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from scripts.publication_utils import (
    ROOT,
    CONFIG_PATH,
    MANIFEST_PATH,
    check,
    git_output,
    load_publication,
    read_source_csv,
    relative,
    sha256,
)


PUBLICATION = ROOT / "results/processed/PUBLICATION"

OUTPUT = (
    PUBLICATION
    / "verification"
    / "final_evidence_audit.json"
)


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def verify_file(path, expected):
    path = Path(path)

    check(
        path.is_file(),
        f"Missing evidence: {path}",
    )

    actual = sha256(path)

    check(
        actual == expected,
        (
            f"Hash mismatch: {path}\n"
            f"Expected: {expected}\n"
            f"Actual:   {actual}"
        ),
    )

    return {
        "path": relative(path),
        "sha256": actual,
        "bytes": path.stat().st_size,
    }


def verify_heldout(config, manifest):
    print("\nHELD-OUT RAW EVIDENCE")

    index_path = (
        ROOT / config["sources"]["heldout_index"]
    )

    index_record = manifest["individual_files"][
        "heldout_index"
    ]

    verify_file(
        index_path,
        index_record["sha256"],
    )

    index = read_json(index_path)

    configuration = (
        ROOT / config["sources"]["heldout_config"]
    )

    verify_file(
        configuration,
        index["config_sha256"],
    )

    jobs = index["jobs"]

    check(
        len(jobs) == 59,
        "Unexpected evaluation job count",
    )

    job_ids = [
        item["job"]["job_id"]
        for item in jobs
    ]

    check(
        len(set(job_ids)) == len(jobs),
        "Duplicate evaluation job IDs",
    )

    files = []
    total_episodes = 0
    total_decisions = 0

    required = {
        "episodes.csv",
        "steps.csv.gz",
        "provenance.json",
    }

    for item in jobs:
        job_id = item["job"]["job_id"]

        directory = ROOT / item["run_directory"]

        summary = item["summary"]

        hashes = summary["files_sha256"]

        check(
            set(hashes) == required,
            f"Unexpected evidence files: {job_id}",
        )

        for filename, expected in hashes.items():
            record = verify_file(
                directory / filename,
                expected,
            )

            files.append(record)

        episodes = pd.read_csv(
            directory / "episodes.csv"
        )

        check(
            len(episodes) == summary["episodes"],
            f"Episode count mismatch: {job_id}",
        )

        total_episodes += len(episodes)
        total_decisions += summary["decisions"]

        print(
            f"PASS: {job_id} | "
            f"{len(episodes)} episodes"
        )

    check(
        total_episodes == 12980,
        "Unexpected total held-out episodes",
    )

    check(
        len(files) == 177,
        "Unexpected raw evidence file count",
    )

    check(
        len({record["path"] for record in files})
        == len(files),
        "Duplicate held-out evidence paths",
    )

    print(f"\nEvaluation jobs: {len(jobs)}")
    print(f"Episode records: {total_episodes}")
    print(f"Registered decisions: {total_decisions}")
    print(f"Verified raw files: {len(files)}")

    return {
        "jobs": len(jobs),
        "episodes": total_episodes,
        "registered_decisions": total_decisions,
        "files": files,
    }


def verify_recovery(config, manifest):
    print("\nRECOVERY CHECKPOINTS")

    registry, path = read_source_csv(
        config,
        manifest,
        "recovery_summary",
        "recovery_training_registry.csv",
    )

    check(
        len(registry) == 30,
        "Expected 30 recovery policies",
    )

    check(
        registry["checkpoint_sha256"].nunique() == 30,
        "Duplicate recovery checkpoint hashes",
    )

    verified = []

    for row in registry.itertuples(index=False):
        directory = ROOT / row.training_run

        check(
            directory.is_dir(),
            f"Missing training directory: {directory}",
        )

        candidates = sorted(
            directory.rglob("*.zip")
        )

        matches = [
            candidate
            for candidate in candidates
            if sha256(candidate) == row.checkpoint_sha256
        ]

        check(
            len(matches) >= 1,
            (
                "Missing or altered recovery checkpoint: "
                f"{row.training_run}"
            ),
        )

        record = verify_file(
            matches[0],
            row.checkpoint_sha256,
        )

        verified.append(record)

        print(
            f"PASS: {row.origin_experiment} | "
            f"seed={row.training_seed}"
        )

    print(
        f"Verified recovery checkpoints: "
        f"{len(verified)}"
    )

    return {
        "registry": relative(path),
        "policies": len(verified),
        "files": verified,
    }


def verify_tables(directory, provenance_name, script):
    print(f"\nTABLES: {directory.name}")

    path = directory / provenance_name

    check(
        path.is_file(),
        f"Missing table provenance: {path}",
    )

    provenance = read_json(path)

    verify_file(
        MANIFEST_PATH,
        provenance["publication_manifest_sha256"],
    )

    verify_file(
        CONFIG_PATH,
        provenance["publication_config_sha256"],
    )

    verify_file(
        ROOT / "scripts" / script,
        provenance["script_sha256"],
    )

    inputs = provenance["input_sha256"]
    outputs = provenance["output_sha256"]

    check(
        bool(inputs) and bool(outputs),
        "Empty table provenance",
    )

    for filename, digest in inputs.items():
        verify_file(
            ROOT / filename,
            digest,
        )

    for filename, digest in outputs.items():
        verify_file(
            directory / filename,
            digest,
        )

    print(f"Verified inputs: {len(inputs)}")
    print(f"Verified outputs: {len(outputs)}")

    return {
        "directory": relative(directory),
        "inputs_verified": len(inputs),
        "outputs_verified": len(outputs),
        "provenance_sha256": sha256(path),
    }


def main():
    print("FINAL EVIDENCE AUDIT\n")

    config, manifest = load_publication()

    heldout = verify_heldout(
        config,
        manifest,
    )

    recovery = verify_recovery(
        config,
        manifest,
    )

    evidence_tables = verify_tables(
        PUBLICATION / "tables",
        "table_provenance.json",
        "build_evidence_tables.py",
    )

    reproduction_tables = verify_tables(
        PUBLICATION / "reproduction_tables",
        "reproduction_table_provenance.json",
        "build_reproduction_tables.py",
    )

    report = {
        "verified_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "git_commit": git_output(
            "rev-parse",
            "HEAD",
        ),
        "script_sha256": sha256(
            Path(__file__).resolve()
        ),
        "heldout": heldout,
        "recovery": recovery,
        "evidence_tables": evidence_tables,
        "reproduction_tables": reproduction_tables,
    }

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\nFINAL EVIDENCE SUMMARY")
    print(f"Held-out jobs: {heldout['jobs']}")
    print(f"Held-out episodes: {heldout['episodes']}")
    print(f"Held-out raw files: {len(heldout['files'])}")
    print(f"Recovery policies: {recovery['policies']}")

    print(f"\nSaved: {relative(OUTPUT)}")

    print("\nFINAL EVIDENCE AUDIT COMPLETE")


if __name__ == "__main__":
    main()
"""Audit repository contents before computational freeze."""

import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = (
    ROOT
    / "results"
    / "processed"
    / "PUBLICATION"
    / "verification"
    / "repository_audit.json"
)

LARGE_FILE_BYTES = 50_000_000
GITHUB_LIMIT_BYTES = 100 * 1024 * 1024


def git_paths(*args):
    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        capture_output=True,
        check=True,
    )

    return sorted(
        path
        for path in result.stdout.decode("utf-8").split("\0")
        if path
    )


def git_text(*args):
    return subprocess.run(
        ["git", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def file_records(paths):
    records = []

    for name in paths:
        path = ROOT / name

        if not path.is_file():
            continue

        records.append(
            {
                "path": name,
                "bytes": path.stat().st_size,
            }
        )

    return sorted(
        records,
        key=lambda record: record["bytes"],
        reverse=True,
    )


def print_records(title, records, limit=20):
    print(f"\n{title}")

    if not records:
        print("None")
        return

    for record in records[:limit]:
        size = record["bytes"] / 1e6

        print(
            f"{size:10.3f} MB  "
            f"{record['path']}"
        )


def main():
    print("REPOSITORY AUDIT\n")

    tracked = git_paths(
        "ls-files",
        "-z",
    )

    untracked = git_paths(
        "ls-files",
        "--others",
        "--exclude-standard",
        "-z",
    )

    ignored_tracked = git_paths(
        "ls-files",
        "--cached",
        "--ignored",
        "--exclude-standard",
        "-z",
    )

    tracked_records = file_records(tracked)
    untracked_records = file_records(untracked)

    candidate_records = (
        tracked_records + untracked_records
    )

    tracked_bytes = sum(
        record["bytes"]
        for record in tracked_records
    )

    untracked_bytes = sum(
        record["bytes"]
        for record in untracked_records
    )

    large = [
        record
        for record in candidate_records
        if record["bytes"] >= LARGE_FILE_BYTES
    ]

    oversized = [
        record
        for record in candidate_records
        if record["bytes"] >= GITHUB_LIMIT_BYTES
    ]

    literature = [
        record
        for record in candidate_records
        if record["path"].startswith("literature/")
    ]

    checkpoints = [
        record
        for record in candidate_records
        if (
            "checkpoints"
            in Path(record["path"]).parts
            or Path(record["path"]).suffix.lower()
            in {".pt", ".pth", ".zip"}
        )
    ]

    raw_trajectories = [
        record
        for record in candidate_records
        if (
            record["path"].startswith("results/raw/")
            and Path(record["path"]).name
            in {"steps.csv", "steps.csv.gz"}
        )
    ]

    parameter_names = {
        "Quest.csv",
        "vpatient_params.csv",
        "sensor_params.csv",
        "pump_params.csv",
    }

    patient_parameters = [
        record
        for record in candidate_records
        if Path(record["path"]).name
        in parameter_names
    ]

    private_paper = [
        record
        for record in candidate_records
        if record["path"].startswith("paper/")
    ]

    print(f"Commit: {git_text('rev-parse', 'HEAD')}")
    print(f"Tracked files: {len(tracked)}")
    print(f"Untracked eligible files: {len(untracked)}")
    print(f"Tracked size: {tracked_bytes / 1e6:.3f} MB")
    print(f"Untracked size: {untracked_bytes / 1e6:.3f} MB")
    print(
        "Combined candidate size: "
        f"{(tracked_bytes + untracked_bytes) / 1e6:.3f} MB"
    )

    print_records(
        "LARGEST TRACKED FILES",
        tracked_records,
    )

    print_records(
        "LARGEST UNTRACKED FILES",
        untracked_records,
    )

    print_records(
        "FILES AT LEAST 50 MB",
        large,
    )

    print_records(
        "FILES AT OR ABOVE GITHUB LIMIT",
        oversized,
    )

    print_records(
        "LITERATURE FILES",
        literature,
        limit=len(literature),
    )

    print_records(
        "CHECKPOINT AND ARCHIVE CANDIDATES",
        checkpoints,
    )

    print_records(
        "RAW TRAJECTORY CANDIDATES",
        raw_trajectories,
    )

    print_records(
        "UPSTREAM PATIENT PARAMETER FILES",
        patient_parameters,
    )

    print_records(
        "PRIVATE PAPER FILES",
        private_paper,
    )

    print("\nTRACKED FILES MATCHING IGNORE RULES")

    if ignored_tracked:
        for path in ignored_tracked:
            print(path)
    else:
        print("None")

    report = {
        "git_commit": git_text(
            "rev-parse",
            "HEAD",
        ),
        "tracked_files": len(tracked),
        "untracked_files": len(untracked),
        "tracked_bytes": tracked_bytes,
        "untracked_bytes": untracked_bytes,
        "large_files": large,
        "oversized_files": oversized,
        "literature_files": literature,
        "checkpoint_candidates": checkpoints,
        "raw_trajectory_candidates": raw_trajectories,
        "patient_parameter_candidates": patient_parameters,
        "private_paper_candidates": private_paper,
        "ignored_tracked_files": ignored_tracked,
    }

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print(f"\nSaved: {OUTPUT.relative_to(ROOT)}")

    blockers = (
        oversized
        or private_paper
        or patient_parameters
    )

    if blockers:
        raise RuntimeError(
            "Repository publication blockers detected"
        )

    print("\nREPOSITORY INVENTORY COMPLETE")


if __name__ == "__main__":
    main()
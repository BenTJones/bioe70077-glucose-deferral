"""Verify saved recovery-mechanism evidence."""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CONFIG = ROOT / "configs/recovery_mechanisms.json"

MECHANISM_RUN = "20261221T005607530988Z"

PREVIOUS_RUN = "20261221T003521248525Z"

EXPECTED_ANALYSIS_COMMIT = (
    "96fed9f7cf2f9d0efe69f428e2e69cadba8439ae"
)

EXPECTED_RECOVERY_COMMIT = (
    "7135e96cd275162326150aefdc9b0834b31ed801"
)

EXPECTED_PROVENANCE_SHA256 = (
    "4f9a7898a0608341fc7a1d23d8ece01c600b225e56c3ed6435519dfd165b545e"
)

EXPECTED_OUTPUTS = {
    "episode_action_diagnostics.csv",
    "patient_action_summary.csv",
    "policy_action_summary.csv",
    "condition_action_summary.csv",
    "patient_dosing_contrasts.csv",
    "learning_summary.csv",
    "training_progress.csv",
    "training_episodes.csv",
}

def load_json(path):

    if not path.is_file():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8")
    )

def sha256(path):

    if not path.is_file():
        raise FileNotFoundError(path)

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()

def verify_hash(path, expected):

    actual = sha256(path)

    if actual != expected:

        raise RuntimeError(
            f"SHA-256 mismatch: {path}\n"
            f"Expected: {expected}\n"
            f"Actual:   {actual}"
        )

    print(f"  PASS  {path.name}")

    return actual

def verify_output_register(
    directory,
    provenance,
    expected_count,
    expected_names=None,
):

    hashes = provenance.get("output_sha256")

    if not isinstance(hashes, dict) or not hashes:
        raise RuntimeError("Missing output hash register")

    if len(hashes) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} outputs, "
            f"found {len(hashes)}"
        )

    if expected_names is not None:

        registered = set(hashes)

        if registered != expected_names:

            missing = expected_names - registered
            unexpected = registered - expected_names

            raise RuntimeError(
                f"Missing outputs: {sorted(missing)}\n"
                f"Unexpected outputs: {sorted(unexpected)}"
            )

    for name, expected in sorted(hashes.items()):

        if Path(name).name != name:
            raise RuntimeError(
                f"Unexpected output filename: {name}"
            )

        verify_hash(
            directory / name,
            expected,
        )

    return len(hashes)

def verify_implementation(commit):

    files = [
        "scripts/analyse_recovery_mechanisms.py",
        "configs/recovery_mechanisms.json",
    ]

    result = subprocess.run(
        [
            "git",
            "diff",
            "--exit-code",
            commit,
            "--",
            *files,
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )

    if result.returncode == 1:
        raise RuntimeError(
            "Mechanism implementation differs from "
            "the recorded analysis commit.\n"
            f"{result.stdout}"
        )

    if result.returncode != 0:
        raise RuntimeError(result.stderr)

    print("  PASS  Mechanism implementation unchanged")

def compare_previous_run(
    previous_directory,
    current_directory,
):

    print("\nPREVIOUS RUN COMPARISON")

    if not previous_directory.is_dir():

        print("  SKIP  Previous run unavailable")
        return

    for name in sorted(EXPECTED_OUTPUTS):

        previous = sha256(
            previous_directory / name
        )

        current = sha256(
            current_directory / name
        )

        if previous != current:

            raise RuntimeError(
                f"Outputs differ between runs: {name}"
            )

        print(f"  IDENTICAL  {name}")

def main():

    config = load_json(CONFIG)

    directory = (
        ROOT
        / config["output_directory"]
        / MECHANISM_RUN
    )

    previous_directory = (
        ROOT
        / config["output_directory"]
        / PREVIOUS_RUN
    )

    summary_directory = (
        ROOT / config["recovery_summary"]
    )

    provenance_path = (
        directory / "provenance.json"
    )

    evidence_path = (
        summary_directory
        / "recovery_evidence_register.json"
    )

    print("RECOVERY MECHANISM VERIFICATION")

    print("\nAnalysis directory:")
    print(directory.relative_to(ROOT))

    print("\nPROVENANCE INTEGRITY")

    verify_hash(
        provenance_path,
        EXPECTED_PROVENANCE_SHA256,
    )

    provenance = load_json(provenance_path)

    if provenance["experiment_id"] != config["experiment_id"]:
        raise RuntimeError("Experiment ID mismatch")

    if provenance["analysis_commit"] != EXPECTED_ANALYSIS_COMMIT:
        raise RuntimeError("Unexpected analysis commit")

    verify_hash(
        CONFIG,
        provenance["config_sha256"],
    )

    verify_hash(
        evidence_path,
        provenance["recovery_evidence_sha256"],
    )

    evidence = load_json(evidence_path)

    if evidence["analysis_commit"] != EXPECTED_RECOVERY_COMMIT:
        raise RuntimeError("Unexpected recovery summary commit")

    if (
        evidence["analysis_commit"]
        != provenance["recovery_analysis_commit"]
    ):
        raise RuntimeError("Recovery analysis commit mismatch")

    verify_hash(
        ROOT / config["recovery_config"],
        evidence["config_sha256"],
    )

    print("\nIMPLEMENTATION INTEGRITY")

    verify_implementation(
        provenance["analysis_commit"]
    )

    print("\nMECHANISM OUTPUT HASHES")

    mechanism_count = verify_output_register(
        directory,
        provenance,
        expected_count=8,
        expected_names=EXPECTED_OUTPUTS,
    )

    print("\nRECOVERY SUMMARY OUTPUT HASHES")

    summary_count = verify_output_register(
        summary_directory,
        evidence,
        expected_count=11,
    )

    compare_previous_run(
        previous_directory,
        directory,
    )

    print("\nRECORDED ANALYSIS COUNTS")

    print(
        "Unique policies:",
        provenance["unique_policies"],
    )

    print(
        "Validation episodes:",
        provenance["validation_episodes"],
    )

    print(
        "Validation decisions:",
        provenance["validation_decisions"],
    )

    print("\nINTEGRITY VERIFICATION PASSED")

    print(
        "Mechanism output hashes:",
        mechanism_count,
    )

    print(
        "Recovery summary output hashes:",
        summary_count,
    )


if __name__ == "__main__":
    main()
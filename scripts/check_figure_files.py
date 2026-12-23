
"""Verify publication figures against recorded provenance."""

import json
from datetime import datetime, timezone
from pathlib import Path

from scripts.publication_utils import (
    ROOT,
    CONFIG_PATH,
    MANIFEST_PATH,
    check,
    load_publication,
    sha256,
)


FIGURES = ROOT / "figures"

EXPECTED_FIGURES = [
    "fig01_learning_curves",
    "fig02_primary_results",
    "fig03_disagreement_informativeness",
    "fig04_recovery_outcomes",
    "fig05_learning_and_responsiveness",
    "fig06_critic_diagnostics",
    "fig07_aggregate_performance",
    "fig08_rate_sensitivity",
    "figS01_trajectories_adult",
    "figS01_trajectories_adolescent",
    "figS01_trajectories_child",
]

EXPECTED_FORMATS = {"pdf", "svg", "png"}


def verify_hash(path, expected):
    path = Path(path)

    check(
        path.is_file(),
        f"Missing file: {path}",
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

    return actual


def verify_figure(name):
    provenance_path = (
        FIGURES / f"{name}_provenance.json"
    )

    check(
        provenance_path.is_file(),
        f"Missing provenance: {name}",
    )

    provenance = json.loads(
        provenance_path.read_text(encoding="utf-8")
    )

    check(
        provenance["figure"] == name,
        f"Figure name mismatch: {name}",
    )

    manifest_path = ROOT / provenance["source_manifest"]

    check(
        manifest_path.resolve() == MANIFEST_PATH.resolve(),
        f"Unexpected source manifest: {name}",
    )

    verify_hash(
        manifest_path,
        provenance["source_manifest_sha256"],
    )

    verify_hash(
        CONFIG_PATH,
        provenance["configuration_sha256"],
    )

    verify_hash(
        ROOT / provenance["plot_script"],
        provenance["plot_script_sha256"],
    )

    verify_hash(
        ROOT / "scripts/publication_utils.py",
        provenance["utilities_sha256"],
    )

    inputs = provenance["input_sha256"]

    check(
        bool(inputs),
        f"No recorded figure inputs: {name}",
    )

    for relative, expected in inputs.items():
        verify_hash(ROOT / relative, expected)

    outputs = provenance["output_sha256"]

    expected_names = {
        f"{name}.{extension}"
        for extension in EXPECTED_FORMATS
    }

    check(
        set(outputs) == expected_names,
        f"Unexpected figure exports: {name}",
    )

    for filename, expected in outputs.items():
        verify_hash(FIGURES / filename, expected)

    return {
        "figure": name,
        "status": "passed",
        "inputs_verified": len(inputs),
        "outputs_verified": len(outputs),
        "generation_commit": provenance["git_commit"],
        "provenance_sha256": sha256(provenance_path),
    }


def main():
    print("FIGURE PROVENANCE VERIFICATION\n")

    load_publication()

    results = []

    for name in EXPECTED_FIGURES:
        try:
            result = verify_figure(name)

            print(
                f"PASS: {name} | "
                f"{result['inputs_verified']} inputs | "
                f"{result['outputs_verified']} outputs"
            )

        except (RuntimeError, KeyError, OSError, ValueError) as exc:
            result = {
                "figure": name,
                "status": "failed",
                "error": str(exc),
            }

            print(f"FAIL: {name}")
            print(f"  {exc}")

        results.append(result)

    passed = sum(
        result["status"] == "passed"
        for result in results
    )

    report = {
        "verified_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "expected_figures": len(EXPECTED_FIGURES),
        "passed": passed,
        "failed": len(EXPECTED_FIGURES) - passed,
        "results": results,
    }

    output = (
        ROOT
        / "results/processed/PUBLICATION"
        / "verification"
        / "figure_verification.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print(
        f"\nFigures passed: "
        f"{passed}/{len(EXPECTED_FIGURES)}"
    )

    print(f"Saved: {output.relative_to(ROOT)}")

    check(
        passed == len(EXPECTED_FIGURES),
        "Figure verification failed",
    )

    print("\nFIGURE VERIFICATION COMPLETE")


if __name__ == "__main__":
    main()

"""Prepare a pinned evidence manifest for publication."""

import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from scripts.verify_recovery_mechanisms import (
    ROOT,
    load_json,
    sha256,
)


CONFIG = ROOT / "configs/publication.json"


SOURCE_FILES = {
    "benchmark": [
        "config.json",
        "evaluation/random_baseline.csv",
        "evaluation/ppo_seed_101.csv",
        "evaluation/ppo_seed_201.csv",
        "evaluation/ppo_seed_301.csv",
    ],
    "primary": [
        "provenance.json",
        "all_episodes.csv",
        "primary_episodes.csv",
        "ensemble_summary.csv",
        "cohort_summary.csv",
        "paired_contrasts.csv",
        "patient_contrasts.csv",
        "candidate_cohort_summary.csv",
    ],
    "rate_matching": [
        "provenance.json",
        "all_matches.csv",
        "primary_matches.csv",
        "primary_summary.csv",
        "candidate_outcomes.csv",
    ],
    "disagreement": [
        "provenance.json",
        "config.json",
        "ensemble_summary.csv",
        "cohort_summary.csv",
        "episode_coverage.csv",
        "score_summary.csv",
    ],
    "failure_mechanisms": [
        "provenance.json",
        "config.json",
        "cohort_summary.csv",
        "ensemble_summary.csv",
        "patient_summary.csv",
        "failure_episodes.csv",
        "paired_cf_episodes.csv",
        "selected_cases.csv",
    ],
    "failure_trajectories": [
        "provenance.json",
        "config.json",
        "ensemble_summary.csv",
        "selected_cases.csv",
        "selected_trajectories.csv.gz",
        "ungated_episode_diagnostics.csv",
    ],
    "recovery_summary": [
        "recovery_evidence_register.json",
        "recovery_training_registry.csv",
        "recovery_policy_results.csv",
        "recovery_policy_appearances.csv",
        "recovery_condition_summary.csv",
        "recovery_patient_summary.csv",
        "recovery_paired_contrasts.csv",
        "recovery_effect_summary.csv",
        "recovery_factorial_effects.csv",
        "recovery_compute_summary.csv",
        "recovery_unique_validation_episodes.csv",
        "recovery_nominal_summary.csv",
    ],
    "recovery_mechanisms": [
        "provenance.json",
        "episode_action_diagnostics.csv",
        "patient_action_summary.csv",
        "policy_action_summary.csv",
        "condition_action_summary.csv",
        "patient_dosing_contrasts.csv",
        "learning_summary.csv",
        "training_progress.csv",
        "training_episodes.csv",
    ],
}


SINGLE_FILES = [
    "ensemble_registry",
    "heldout_config",
    "heldout_index",
]


ANALYSIS_SCRIPTS = {
    "primary": "scripts/analyse_heldout.py",
    "rate_matching": "scripts/analyse_rate_matching.py",
    "disagreement": "scripts/analyse_disagreement.py",
    "failure_mechanisms": (
        "scripts/analyse_failure_mechanisms.py"
    ),
    "failure_trajectories": (
        "scripts/analyse_failure_trajectories.py"
    ),
}


def check(condition, message):

    if not condition:
        raise RuntimeError(message)


def relative(path):

    return path.relative_to(ROOT).as_posix()


def git_output(*arguments):

    return subprocess.check_output(
        ["git", *arguments],
        cwd=ROOT,
        text=True,
    ).strip()


def verify_digest(path, expected):

    actual = sha256(path)

    check(
        actual == expected,
        f"Historical hash mismatch: {relative(path)}\n"
        f"Expected: {expected}\n"
        f"Actual:   {actual}",
    )

    return actual


def inspect_file(path, historical_hash=None):

    if not path.is_file():
        raise FileNotFoundError(path)

    if historical_hash is None:

        digest = sha256(path)
        status = "publication_pin_only"

    else:

        digest = verify_digest(
            path,
            historical_hash,
        )

        status = "historical_hash_verified"

    return {
        "path": relative(path),
        "bytes": path.stat().st_size,
        "sha256": digest,
        "verification": status,
    }


def inspect_directory(name, directory):

    check(
        directory.is_dir(),
        f"Missing source directory: {directory}",
    )

    provenance = {}

    if name == "recovery_summary":

        provenance = load_json(
            directory / "recovery_evidence_register.json"
        )

    elif name != "benchmark":

        provenance = load_json(
            directory / "provenance.json"
        )

    historical = provenance.get(
        "output_sha256",
        {},
    )

    check(
        isinstance(historical, dict),
        f"Invalid hash register: {name}",
    )

    if name in {
        "disagreement",
        "failure_mechanisms",
        "failure_trajectories",
        "recovery_summary",
        "recovery_mechanisms",
    }:

        check(
            bool(historical),
            f"Missing historical hash register: {name}",
        )

    records = []

    for filename in SOURCE_FILES[name]:

        path = directory / filename

        record = inspect_file(
            path,
            historical.get(filename),
        )

        records.append(record)

    registered = set(historical)

    selected = set(SOURCE_FILES[name])

    unexpected = registered - selected

    check(
        not unexpected,
        f"Unaccounted registered outputs in {name}: "
        f"{sorted(unexpected)}",
    )

    verified = sum(
        record["verification"]
        == "historical_hash_verified"
        for record in records
    )

    print(
        f"  {name:<24}"
        f"files={len(records):>3}  "
        f"historical={verified:>3}  "
        f"new pins={len(records) - verified:>3}"
    )

    return {
        "directory": relative(directory),
        "files": records,
        "historical_hashes_verified": verified,
        "publication_only_pins": len(records) - verified,
    }


def verify_heldout_design(config, sources):

    print("\nHELD-OUT DESIGN")

    design = config["design"]

    heldout = load_json(
        sources["heldout_config"]
    )

    index = load_json(
        sources["heldout_index"]
    )

    registry = load_json(
        sources["ensemble_registry"]
    )

    verify_digest(
        sources["heldout_config"],
        index["config_sha256"],
    )

    verify_digest(
        sources["ensemble_registry"],
        heldout["checkpoint_index_sha256"],
    )

    check(
        heldout["partition"] == "test",
        "Incorrect held-out partition",
    )

    check(
        heldout["primary_target_pct"]
        == design["primary_target_pct"],
        "Primary intervention target mismatch",
    )

    check(
        heldout["rate_tolerance_pp"]
        == design["rate_tolerance_pp"],
        "Intervention tolerance mismatch",
    )

    check(
        set(heldout["cohorts"])
        == set(design["cohort_order"]),
        "Cohort mismatch",
    )

    members = registry["members"]

    check(
        len(members) == 25,
        "Expected 25 original ensemble policies",
    )

    check(
        len(
            {
                member["checkpoint_sha256"]
                for member in members
            }
        ) == 25,
        "Duplicate original ensemble checkpoints",
    )

    check(
        len(
            {
                member["seed"]
                for member in members
            }
        ) == 25,
        "Duplicate original training seeds",
    )

    ensemble_ids = {
        member["ensemble_id"]
        for member in members
    }

    check(
        ensemble_ids == set(design["ensemble_ids"]),
        "Original ensemble ID mismatch",
    )

    for ensemble_id in design["ensemble_ids"]:

        group = [
            member
            for member in members
            if member["ensemble_id"] == ensemble_id
        ]

        check(
            len(group) == 5,
            f"Incorrect ensemble size: {ensemble_id}",
        )

    budgets = {
        member["training_summary"]["actual_timesteps"]
        for member in members
    }

    check(
        budgets == {251904},
        "Original ensemble training budget mismatch",
    )

    expected_jobs = {
        job["job_id"]: job
        for job in heldout["jobs"]
    }

    indexed_jobs = {
        entry["job"]["job_id"]: entry["job"]
        for entry in index["jobs"]
    }

    check(
        len(expected_jobs)
        == len(heldout["jobs"])
        == len(indexed_jobs)
        == len(index["jobs"])
        == 59,
        "Unexpected or duplicate held-out jobs",
    )

    check(
        expected_jobs == indexed_jobs,
        "Frozen held-out job definitions differ",
    )

    total_episodes = sum(
        entry["summary"]["episodes"]
        for entry in index["jobs"]
    )

    check(
        total_episodes
        == design["expected_heldout_episodes"],
        "Held-out episode total mismatch",
    )

    print("  Original policies:", len(members))
    print("  Independent ensembles:", len(ensemble_ids))
    print("  Held-out jobs:", len(indexed_jobs))
    print("  Held-out episodes:", total_episodes)

    print(
        "  Primary target (%):",
        heldout["primary_target_pct"],
    )

    print(
        "  Rate tolerance (pp):",
        heldout["rate_tolerance_pp"],
    )


def verify_analysis_links(sources):

    print("\nANALYSIS SOURCE LINKS")

    for name, script in ANALYSIS_SCRIPTS.items():

        provenance = load_json(
            sources[name] / "provenance.json"
        )

        verify_digest(
            ROOT / script,
            provenance["analysis_script_sha256"],
        )

        verify_digest(
            sources["heldout_index"],
            provenance["evaluation_index_sha256"],
        )

        if name in {"primary", "rate_matching"}:

            verify_digest(
                sources["heldout_config"],
                provenance["config_sha256"],
            )

        else:

            verify_digest(
                sources["heldout_config"],
                provenance["evaluation_config_sha256"],
            )

        print(f"  PASS  {name}")

    mechanism = load_json(
        sources["recovery_mechanisms"]
        / "provenance.json"
    )

    evidence_path = (
        sources["recovery_summary"]
        / "recovery_evidence_register.json"
    )

    verify_digest(
        evidence_path,
        mechanism["recovery_evidence_sha256"],
    )

    evidence = load_json(evidence_path)

    check(
        mechanism["recovery_analysis_commit"]
        == evidence["analysis_commit"],
        "Recovery summary commit mismatch",
    )

    print("  PASS  recovery_mechanisms")


def verify_primary_records(config, sources):

    print("\nPRIMARY ANALYSIS RECORDS")

    design = config["design"]

    primary = pd.read_csv(
        sources["primary"] / "primary_episodes.csv"
    )

    ensemble = pd.read_csv(
        sources["primary"] / "ensemble_summary.csv"
    )

    contrasts = pd.read_csv(
        sources["primary"] / "paired_contrasts.csv"
    )

    check(
        len(primary) == design["expected_primary_episodes"],
        "Primary episode count mismatch",
    )

    check(
        set(primary["controller"])
        == {"A", "B", "C", "D", "F", "G"},
        "Primary controller set mismatch",
    )

    check(
        not primary.duplicated(
            [
                "job_id",
                "patient_name",
                "episode_seed",
            ]
        ).any(),
        "Duplicate primary episodes",
    )

    selected = contrasts[
        contrasts["contrast"]
        == design["primary_contrast"]
    ]

    check(
        len(selected) == 3
        and set(selected["cohort"])
        == set(design["cohort_order"]),
        "Missing primary cohort contrasts",
    )

    for cohort in design["cohort_order"]:

        group = ensemble[
            ensemble["cohort"] == cohort
        ]

        comparison = group[
            group["controller"].isin(["C", "F"])
        ]

        check(
            len(comparison) == 10,
            f"Unexpected primary comparison size: {cohort}",
        )

        for controller in ["C", "F"]:

            ids = set(
                comparison.loc[
                    comparison["controller"] == controller,
                    "ensemble_id",
                ]
            )

            check(
                ids == set(design["ensemble_ids"]),
                f"Missing ensembles: {cohort}, {controller}",
            )

    print("  Primary episodes:", len(primary))

    print(
        "  Primary terminations:",
        int(primary["terminated"].sum()),
    )

    print(
        "  Primary contrasts:",
        design["primary_contrast"],
    )

    columns = [
        "cohort",
        "tbr_70_pct_diff",
        "deferral_rate_pct_diff",
        "ci_lower",
        "ci_upper",
        "ensembles_within_rate_tolerance",
    ]

    print(
        selected[columns]
        .round(6)
        .to_string(index=False)
    )


def verify_recovery_records(config, sources):

    print("\nRECOVERY ANALYSIS RECORDS")

    design = config["design"]

    policies = pd.read_csv(
        sources["recovery_summary"]
        / "recovery_policy_results.csv"
    )

    episodes = pd.read_csv(
        sources["recovery_mechanisms"]
        / "episode_action_diagnostics.csv"
    )

    check(
        len(policies)
        == design["expected_recovery_policies"],
        "Recovery policy count mismatch",
    )

    check(
        policies["policy_id"].nunique()
        == len(policies),
        "Duplicate recovery policies",
    )

    check(
        len(episodes)
        == design["expected_recovery_episodes"],
        "Recovery episode count mismatch",
    )

    check(
        set(episodes["policy_id"])
        == set(policies["policy_id"]),
        "Recovery policy identifiers differ",
    )

    print("  Recovery policies:", len(policies))
    print("  Recovery episodes:", len(episodes))

    print(
        "  Recovery decisions:",
        int(episodes["decisions"].sum()),
    )


def main():

    config = load_json(CONFIG)

    sources = {
        name: ROOT / path
        for name, path in config["sources"].items()
    }

    print("PUBLICATION SOURCE PREPARATION")

    print("\nSOURCE INVENTORY")

    inventory = {}

    for name, filenames in SOURCE_FILES.items():

        inventory[name] = inspect_directory(
            name,
            sources[name],
        )

    individual = {}

    for name in SINGLE_FILES:

        individual[name] = inspect_file(
            sources[name]
        )

    verify_heldout_design(config, sources)

    verify_analysis_links(sources)

    verify_primary_records(config, sources)

    verify_recovery_records(config, sources)

    total_files = (
        sum(
            len(group["files"])
            for group in inventory.values()
        )
        + len(individual)
    )

    historical_count = sum(
        group["historical_hashes_verified"]
        for group in inventory.values()
    )

    run_id = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")

    manifest = {
        "experiment_id": config["experiment_id"],
        "run_id": run_id,
        "git_commit": git_output("rev-parse", "HEAD"),
        "git_status": git_output("status", "--short"),
        "publication_config_sha256": sha256(CONFIG),
        "preparation_script_sha256": sha256(
            Path(__file__)
        ),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "matplotlib_version": matplotlib.__version__,
        "source_count": total_files,
        "registered_output_hashes_verified": (
            historical_count
        ),
        "directories": inventory,
        "individual_files": individual,
    }

    output = (
        ROOT
        / config["output"]["manifests"]
        / run_id
    )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    manifest_path = (
        output / "publication_sources.json"
    )

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=4,
        ),
        encoding="utf-8",
    )

    print("\nPUBLICATION SOURCE PREPARATION PASSED")

    print("  Total input files:", total_files)

    print(
        "  Registered output hashes verified:",
        historical_count,
    )

    print(
        "  Manifest SHA-256:",
        sha256(manifest_path),
    )

    print(
        "  Saved:",
        relative(manifest_path),
    )


if __name__ == "__main__":
    main()
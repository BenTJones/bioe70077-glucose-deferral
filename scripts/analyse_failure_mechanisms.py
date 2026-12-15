import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

from scripts.analyse_disagreement import (
    read_json,
    sha256,
    git_command,
)


ROOT = Path(__file__).resolve().parents[1]

PAIR_KEYS = [
    "cohort",
    "ensemble_id",
    "patient_name",
    "episode_seed",
]

COLUMNS = [
    "job_id",
    "ensemble_id",
    "controller",
    "cohort",
    "patient_name",
    "episode_seed",
    "initial_bg",
    "final_bg",
    "terminated",
    "completed_steps",
    "expected_steps",
    "elapsed_minutes",
    "completion_pct",
    "tbr_70_pct",
    "tbr_54_pct",
    "tir_pct",
    "tar_180_pct",
    "mean_insulin_rate",
    "total_insulin_u",
    "deferral_rate_pct",
]


def classify_termination(
    terminated,
    final_bg,
    lower=10.0,
    upper=600.0,
):
    if not isinstance(terminated, (bool, np.bool_)):
        raise ValueError("Invalid termination flag")

    if not np.isfinite(final_bg):
        raise ValueError("Invalid final BG")

    if not terminated:
        if final_bg < lower or final_bg > upper:
            raise ValueError(
                "Nonterminated episode outside bounds"
            )

        return "not_terminated"

    if final_bg < lower:
        return "lower_bound"

    if final_bg > upper:
        return "upper_bound"

    return "unclassified"


def select_primary_jobs(evaluation, index):
    primary_target = evaluation["primary_target_pct"]

    primary_ids = {
        f"{row['ensemble_id']}_{row['candidate_id']}"
        for row in evaluation["operating_points"]
        if row["target_rate_pct"] == primary_target
    }

    if len(primary_ids) != 15:
        raise ValueError("Unexpected primary gate count")

    entries = [
        entry
        for entry in index["jobs"]
        if (
            entry["job"]["controller"] in ("A", "B", "D")
            or entry["job"]["job_id"] in primary_ids
        )
    ]

    ids = [entry["job"]["job_id"] for entry in entries]

    if len(ids) != 26 or len(set(ids)) != 26:
        raise ValueError("Invalid primary job inventory")

    if not primary_ids.issubset(ids):
        raise ValueError("Missing primary gate job")

    for controller in ("A", "B", "C", "F", "G"):
        ensembles = [
            entry["job"]["ensemble_id"]
            for entry in entries
            if entry["job"]["controller"] == controller
        ]

        if sorted(ensembles) != [
            "E01", "E02", "E03", "E04", "E05"
        ]:
            raise ValueError(
                f"Invalid ensemble inventory: {controller}"
            )

    if sum(
        entry["job"]["controller"] == "D"
        for entry in entries
    ) != 1:
        raise ValueError("Invalid reference inventory")

    return entries


def load_primary_episodes(entries, config, population):
    patient_cohort = {
        patient: cohort
        for cohort, patients in population["patients"].items()
        for patient in patients
    }

    expected_pairs = {
        (patient, seed)
        for patient in patient_cohort
        for seed in population["episode_seeds"]
    }

    frames = []

    for entry in entries:
        job = entry["job"]

        path = (
            ROOT
            / entry["run_directory"]
            / "episodes.csv"
        )

        expected_hash = entry["summary"][
            "files_sha256"
        ]["episodes.csv"]

        if sha256(path) != expected_hash:
            raise ValueError(f"Hash mismatch: {path}")

        frame = pd.read_csv(
            path,
            usecols=COLUMNS,
        )

        if len(frame) != entry["summary"]["episodes"]:
            raise ValueError("Episode count mismatch")

        for field in ("job_id", "controller"):
            if not frame[field].eq(job[field]).all():
                raise ValueError(
                    f"Job identity mismatch: {field}"
                )

        if job["controller"] == "D":
            frame["ensemble_id"] = "reference"

        elif not frame["ensemble_id"].eq(
            job["ensemble_id"]
        ).all():
            raise ValueError("Ensemble identity mismatch")

        keys = ["patient_name", "episode_seed"]

        if frame.duplicated(keys).any():
            raise ValueError("Duplicate episodes")

        observed_pairs = set(
            frame[keys].itertuples(
                index=False,
                name=None,
            )
        )

        if observed_pairs != expected_pairs:
            raise ValueError("Patient/scenario mismatch")

        if not frame["cohort"].eq(
            frame["patient_name"].map(patient_cohort)
        ).all():
            raise ValueError("Cohort mismatch")

        if frame["terminated"].dtype != bool:
            raise ValueError("Invalid termination column")

        if not frame["expected_steps"].eq(
            config["expected_steps"]
        ).all():
            raise ValueError("Unexpected episode horizon")

        steps = frame["completed_steps"].to_numpy(float)

        if np.any(
            ~np.isfinite(steps)
            | (steps < 1)
            | (steps > config["expected_steps"])
            | (steps != np.floor(steps))
        ):
            raise ValueError("Invalid episode length")

        if not np.allclose(
            frame["completion_pct"],
            100 * steps / config["expected_steps"],
            rtol=0,
            atol=1e-8,
        ):
            raise ValueError("Completion accounting mismatch")

        sample_time = (
            config["horizon_minutes"]
            / config["expected_steps"]
        )

        if not np.allclose(
            frame["elapsed_minutes"],
            steps * sample_time,
            rtol=0,
            atol=1e-8,
        ):
            raise ValueError("Elapsed time mismatch")

        if frame.loc[
            ~frame["terminated"], "completed_steps"
        ].ne(config["expected_steps"]).any():
            raise ValueError("Unexpected incomplete episode")

        if int(frame["terminated"].sum()) != entry[
            "summary"
        ]["terminated"]:
            raise ValueError("Termination count mismatch")

        frames.append(frame)

    data = pd.concat(
        frames,
        ignore_index=True,
    )

    if len(data) != config["expected_episodes"]:
        raise ValueError("Total episode count mismatch")

    data["termination_cause"] = [
        classify_termination(
            terminated,
            final_bg,
            config["terminal_bg_lower"],
            config["terminal_bg_upper"],
        )
        for terminated, final_bg in zip(
            data["terminated"],
            data["final_bg"],
        )
    ]

    return data


def summarise(data, group_columns):
    rows = []

    for key, group in data.groupby(
        group_columns,
        sort=True,
    ):
        if not isinstance(key, tuple):
            key = (key,)

        n = len(group)

        failed = group[group["terminated"]]

        lower = int(
            group["termination_cause"]
            .eq("lower_bound").sum()
        )

        upper = int(
            group["termination_cause"]
            .eq("upper_bound").sum()
        )

        unknown = int(
            group["termination_cause"]
            .eq("unclassified").sum()
        )

        if lower + upper + unknown != len(failed):
            raise ValueError("Failure accounting mismatch")

        rows.append({
            **dict(zip(group_columns, key)),
            "episodes": n,
            "terminated_episodes": len(failed),
            "lower_bound_failures": lower,
            "upper_bound_failures": upper,
            "unclassified_failures": unknown,
            "termination_pct": 100 * len(failed) / n,
            "lower_bound_failure_pct": 100 * lower / n,
            "upper_bound_failure_pct": 100 * upper / n,
            "mean_completion_pct": group[
                "completion_pct"
            ].mean(),
            "mean_elapsed_minutes": group[
                "elapsed_minutes"
            ].mean(),
            "mean_termination_minutes": failed[
                "elapsed_minutes"
            ].mean(),
            "median_termination_minutes": failed[
                "elapsed_minutes"
            ].median(),
            "mean_insulin_rate": group[
                "mean_insulin_rate"
            ].mean(),
            "mean_total_insulin_u": group[
                "total_insulin_u"
            ].mean(),
            "mean_final_bg": group["final_bg"].mean(),
            "mean_tbr_70_pct": group[
                "tbr_70_pct"
            ].mean(),
            "mean_tbr_54_pct": group[
                "tbr_54_pct"
            ].mean(),
            "mean_tir_pct": group["tir_pct"].mean(),
        })

    return pd.DataFrame(rows)


def pair_cf(data):
    outcomes = [
        "job_id",
        "tbr_70_pct",
        "tir_pct",
        "terminated",
        "completion_pct",
        "deferral_rate_pct",
        "mean_insulin_rate",
    ]

    c = data.loc[
        data["controller"].eq("C"),
        PAIR_KEYS + outcomes,
    ]

    f = data.loc[
        data["controller"].eq("F"),
        PAIR_KEYS + outcomes,
    ]

    paired = c.merge(
        f,
        on=PAIR_KEYS,
        suffixes=("_C", "_F"),
        how="outer",
        indicator=True,
        validate="one_to_one",
    )

    if not paired["_merge"].eq("both").all():
        raise ValueError("Incomplete C/F pairing")

    paired = paired.drop(columns="_merge")

    paired["tbr_difference_pp"] = (
        paired["tbr_70_pct_C"]
        - paired["tbr_70_pct_F"]
    )

    paired["deferral_difference_pp"] = (
        paired["deferral_rate_pct_C"]
        - paired["deferral_rate_pct_F"]
    )

    return paired


def select_cases(paired):
    tie_keys = [
        "ensemble_id",
        "patient_name",
        "episode_seed",
    ]

    rows = []

    for cohort, group in paired.groupby("cohort"):
        difference = group["tbr_difference_pp"]

        if not np.isfinite(difference).all():
            raise ValueError("Invalid paired outcomes")

        targets = {
            "minimum_C_minus_F": difference.min(),
            "maximum_C_minus_F": difference.max(),
            "median_C_minus_F": difference.median(),
        }

        for case, target in targets.items():
            distances = (difference - target).abs()

            candidates = group.loc[
                np.isclose(
                    distances,
                    distances.min(),
                    atol=1e-12,
                    rtol=0,
                )
            ].sort_values(tie_keys)

            row = candidates.iloc[0].to_dict()

            row["case"] = case
            row["target_difference_pp"] = float(target)

            rows.append(row)

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    started = time.perf_counter()

    config_path = ROOT / args.config
    config = read_json(config_path)

    evaluation_path = ROOT / config["evaluation_config"]
    index_path = ROOT / config["evaluation_index"]
    population_path = ROOT / config["population_config"]

    evaluation = read_json(evaluation_path)
    index = read_json(index_path)
    population = read_json(population_path)

    if sha256(evaluation_path) != index["config_sha256"]:
        raise ValueError("Frozen configuration mismatch")

    entries = select_primary_jobs(
        evaluation,
        index,
    )

    data = load_primary_episodes(
        entries,
        config,
        population,
    )

    cohort_summary = summarise(
        data,
        ["cohort", "controller"],
    )

    ensemble_summary = summarise(
        data,
        ["cohort", "controller", "ensemble_id"],
    )

    patient_summary = summarise(
        data,
        ["cohort", "controller", "patient_name"],
    )

    paired = pair_cf(data)

    if len(paired) != 1100:
        raise ValueError("Unexpected C/F pair count")

    cases = select_cases(paired)

    if len(cases) != 9:
        raise ValueError("Unexpected case count")

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    out = ROOT / config["output_directory"] / run_id
    out.mkdir(parents=True, exist_ok=False)

    outputs = {
        "failure_episodes.csv": data,
        "cohort_summary.csv": cohort_summary,
        "ensemble_summary.csv": ensemble_summary,
        "patient_summary.csv": patient_summary,
        "paired_cf_episodes.csv": paired,
        "selected_cases.csv": cases,
    }

    for filename, frame in outputs.items():
        frame.to_csv(out / filename, index=False)

    (out / "config.json").write_text(
        json.dumps(config, indent=4),
        encoding="utf-8",
    )

    provenance = {
        "experiment_id": config["experiment_id"],
        "stage": "episode_level",
        "run_id": run_id,
        "git_commit": git_command("rev-parse", "HEAD"),
        "git_status": git_command(
            "status", "--short", "--untracked-files=no"
        ),
        "config_sha256": sha256(config_path),
        "evaluation_config_sha256": sha256(evaluation_path),
        "evaluation_index_sha256": sha256(index_path),
        "population_config_sha256": sha256(population_path),
        "analysis_script_sha256": sha256(Path(__file__)),
        "source_jobs": [
            {
                "job_id": entry["job"]["job_id"],
                "run_directory": entry["run_directory"],
                "episodes_sha256": entry["summary"][
                    "files_sha256"
                ]["episodes.csv"],
            }
            for entry in entries
        ],
        "episodes": len(data),
        "paired_episodes": len(paired),
        "selected_cases": len(cases),
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "runtime_seconds": time.perf_counter() - started,
        "output_sha256": {
            filename: sha256(out / filename)
            for filename in [*outputs, "config.json"]
        },
    }

    (out / "provenance.json").write_text(
        json.dumps(provenance, indent=4, allow_nan=False),
        encoding="utf-8",
    )

    print("\nFAILURE COUNTS")
    print(
        data.groupby([
            "controller",
            "termination_cause",
        ]).size().to_string()
    )

    print("\nCOHORT SUMMARY")
    print(cohort_summary[[
        "cohort",
        "controller",
        "episodes",
        "lower_bound_failures",
        "upper_bound_failures",
        "unclassified_failures",
        "termination_pct",
        "mean_termination_minutes",
        "median_termination_minutes",
        "mean_completion_pct",
        "mean_insulin_rate",
        "mean_total_insulin_u",
    ]].round(4).to_string(index=False))

    print("\nSELECTED REPRESENTATIVE CASES")
    print(cases[[
        "cohort",
        "case",
        "ensemble_id",
        "patient_name",
        "episode_seed",
        "tbr_difference_pp",
        "deferral_difference_pp",
        "terminated_C",
        "terminated_F",
    ]].round(4).to_string(index=False))

    print("\nUNGATED PATIENT SUMMARY")
    print(patient_summary.loc[
        patient_summary["controller"].eq("B"),
        [
            "cohort",
            "patient_name",
            "termination_pct",
            "mean_tbr_70_pct",
            "mean_insulin_rate",
            "mean_completion_pct",
        ],
    ].round(4).to_string(index=False))

    print("\nRuntime:", provenance["runtime_seconds"])
    print("Saved:", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
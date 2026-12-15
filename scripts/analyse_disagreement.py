import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parents[1]

STEP_COLUMNS = [
    "job_id",
    "ensemble_id",
    "controller",
    "cohort",
    "patient_name",
    "episode_seed",
    "decision",
    "sample_time",
    "elapsed_minutes",
    "bg",
    "pre_action_cgm",
    "disagreement",
    "observable_risk_score",
    "saturated_members",
]

EPISODE_COLUMNS = [
    "job_id",
    "ensemble_id",
    "controller",
    "cohort",
    "patient_name",
    "episode_seed",
    "initial_bg",
    "completed_steps",
    "terminated",
]

KEYS = ["patient_name", "episode_seed"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def git_command(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def make_windows(bg, initial_bg, window_steps, threshold):
    bg = np.asarray(bg, dtype=float)

    if bg.ndim != 1 or len(bg) == 0:
        raise ValueError("Expected nonempty BG trajectory")

    if not np.isfinite(bg).all():
        raise ValueError("Invalid BG trajectory")

    if not np.isfinite(initial_bg):
        raise ValueError("Invalid initial BG")

    if window_steps < 1:
        raise ValueError("Invalid prediction window")

    preceding_bg = np.concatenate(
        ([initial_bg], bg[:-1])
    )

    incident = preceding_bg >= threshold

    if len(bg) < window_steps:
        labels = np.empty(0, dtype=bool)
    else:
        windows = sliding_window_view(
            bg,
            window_shape=window_steps,
        )

        labels = np.any(
            windows < threshold,
            axis=1,
        )

    return labels, incident

def average_precision(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)

    if labels.ndim != 1 or scores.ndim != 1:
        raise ValueError("Expected one-dimensional inputs")

    if len(labels) != len(scores):
        raise ValueError("Labels and scores differ in length")

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Nonbinary event labels")

    if not np.isfinite(scores).all():
        raise ValueError("Invalid ranking scores")

    labels = labels.astype(np.int64)
    positives = int(labels.sum())

    if positives == 0:
        return np.nan

    order = np.argsort(
        -scores,
        kind="stable",
    )

    scores = scores[order]
    labels = labels[order]

    # End index of each unique score group.
    ends = np.flatnonzero(
        np.r_[scores[1:] != scores[:-1], True]
    )

    true_positives = np.cumsum(labels)[ends]

    predicted_positives = ends + 1

    precision = (
        true_positives / predicted_positives
    )

    recall = true_positives / positives

    recall_increment = np.diff(
        np.r_[0.0, recall]
    )

    return float(
        np.sum(recall_increment * precision)
    )


def verify_identity(frame, job):
    for key in ("job_id", "ensemble_id", "controller"):
        if not frame[key].eq(job[key]).all():
            raise ValueError(
                f"Job identity mismatch: {key}"
            )


def load_job(entry, config):
    job = entry["job"]
    directory = ROOT / entry["run_directory"]
    summary = entry["summary"]

    if summary["job"] != job:
        raise ValueError("Index job metadata mismatch")

    hashes = summary["files_sha256"]

    for filename in (
        "episodes.csv",
        "steps.csv.gz",
        "provenance.json",
    ):
        actual = sha256(directory / filename)

        if actual != hashes[filename]:
            raise ValueError(
                f"Hash mismatch: {directory / filename}"
            )

    episodes = pd.read_csv(
        directory / "episodes.csv",
        usecols=EPISODE_COLUMNS,
    )

    steps = pd.read_csv(
        directory / "steps.csv.gz",
        usecols=STEP_COLUMNS,
    )

    verify_identity(episodes, job)
    verify_identity(steps, job)

    if len(episodes) != summary["episodes"]:
        raise ValueError("Episode count mismatch")

    if len(steps) != summary["decisions"]:
        raise ValueError("Decision count mismatch")

    if episodes.duplicated(KEYS).any():
        raise ValueError("Duplicate episode identifiers")

    patient_cohort = {
        patient: cohort
        for cohort, patients in config["patients"].items()
        for patient in patients
    }

    expected = {
        (patient, seed)
        for patient in patient_cohort
        for seed in config["episode_seeds"]
    }

    observed = set(
        episodes[KEYS].itertuples(
            index=False,
            name=None,
        )
    )

    if expected != observed:
        raise ValueError(
            "Unexpected or missing patient/scenario pairs"
        )

    step_keys = set(
        steps[KEYS].itertuples(
            index=False,
            name=None,
        )
    )

    if step_keys != expected:
        raise ValueError("Trajectory episode mismatch")

    for frame in (episodes, steps):
        expected_cohort = frame["patient_name"].map(
            patient_cohort
        )

        if not frame["cohort"].eq(expected_cohort).all():
            raise ValueError("Cohort mismatch")

    return episodes, steps


def validate_trajectory(
    trajectory,
    episode,
    sample_time,
    ensemble_size,
):
    n = len(trajectory)

    if n != episode["completed_steps"]:
        raise ValueError("Episode length mismatch")

    if not np.array_equal(
        trajectory["decision"].to_numpy(),
        np.arange(1, n + 1),
    ):
        raise ValueError("Missing or duplicate decisions")

    if not trajectory["sample_time"].eq(sample_time).all():
        raise ValueError("Sampling interval mismatch")

    if not np.allclose(
        trajectory["elapsed_minutes"],
        np.arange(1, n + 1) * sample_time,
        rtol=0,
        atol=1e-9,
    ):
        raise ValueError("Invalid trajectory timestamps")

    scores = trajectory[
        [
            "disagreement",
            "observable_risk_score",
            "pre_action_cgm",
            "saturated_members",
        ]
    ].to_numpy(float)

    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite trajectory scores")

    if np.any(scores[:, 0] < 0):
        raise ValueError("Negative disagreement")

    if not np.allclose(
        scores[:, 1],
        -scores[:, 2],
        rtol=0,
        atol=1e-3,
    ):
        raise ValueError("Observable-risk score mismatch")

    saturated = scores[:, 3]

    if not np.isin(
        saturated,
        np.arange(ensemble_size + 1),
    ).all():
        raise ValueError("Invalid saturation count")


def analyse_job(entry, config):
    episodes, steps = load_job(entry, config)

    sample_time = config["sample_time_minutes"]
    horizon = config["prediction_horizon_minutes"]

    if horizon % sample_time:
        raise ValueError(
            "Prediction horizon is not divisible by sample time"
        )

    window_steps = horizon // sample_time

    threshold = config["event_threshold_mg_dl"]
    ensemble_size = config["ensemble_size"]

    metadata = episodes.set_index(KEYS)

    coverage_rows = []
    window_frames = []

    for key, trajectory in steps.groupby(
        KEYS,
        sort=False,
    ):
        episode = metadata.loc[key]

        trajectory = trajectory.sort_values(
            "decision"
        ).reset_index(drop=True)

        validate_trajectory(
            trajectory,
            episode,
            sample_time,
            ensemble_size,
        )

        labels, incident = make_windows(
            trajectory["bg"].to_numpy(float),
            float(episode["initial_bg"]),
            window_steps,
            threshold,
        )

        n = len(trajectory)
        complete = len(labels)

        incident_complete = incident[:complete]

        coverage_rows.append({
            "ensemble_id": episode["ensemble_id"],
            "cohort": episode["cohort"],
            "patient_name": key[0],
            "episode_seed": int(key[1]),
            "terminated": bool(episode["terminated"]),
            "decisions": n,
            "complete_windows": complete,
            "incomplete_windows": n - complete,
            "positive_windows": int(labels.sum()),
            "incident_states": int(incident.sum()),
            "incident_complete_windows": int(
                incident_complete.sum()
            ),
            "incident_incomplete_windows": int(
                incident[complete:].sum()
            ),
            "incident_positive_windows": int(
                labels[incident_complete].sum()
            ),
        })

        windows = trajectory.iloc[:complete][[
            "ensemble_id",
            "cohort",
            "patient_name",
            "episode_seed",
            "decision",
            "disagreement",
            "observable_risk_score",
        ]].copy()

        windows["event"] = labels
        windows["incident_eligible"] = incident_complete

        window_frames.append(windows)

    score_rows = []

    for cohort, group in steps.groupby("cohort"):
        disagreement = group["disagreement"].to_numpy(float)

        score_rows.append({
            "ensemble_id": entry["job"]["ensemble_id"],
            "cohort": cohort,
            "decisions": len(group),
            "disagreement_mean": float(
                disagreement.mean()
            ),
            "disagreement_sd": float(
                disagreement.std(ddof=0)
            ),
            "disagreement_p05": float(
                np.quantile(disagreement, 0.05)
            ),
            "disagreement_median": float(
                np.median(disagreement)
            ),
            "disagreement_p95": float(
                np.quantile(disagreement, 0.95)
            ),
            "any_member_saturation_pct": float(
                100 * group["saturated_members"].gt(0).mean()
            ),
            "member_saturation_pct": float(
                100 * group["saturated_members"].mean()
                / ensemble_size
            ),
        })

    return (
        pd.DataFrame(coverage_rows),
        pd.concat(window_frames, ignore_index=True),
        pd.DataFrame(score_rows),
    )


def summarise_windows(coverage, windows):
    results = []

    for (ensemble, cohort), counts in coverage.groupby(
        ["ensemble_id", "cohort"]
    ):
        group = windows[
            windows["ensemble_id"].eq(ensemble)
            & windows["cohort"].eq(cohort)
        ]

        for analysis in ("all_states", "incident"):
            if analysis == "incident":
                selected = group[
                    group["incident_eligible"]
                ]

                eligible = int(
                    counts["incident_states"].sum()
                )

                excluded = int(
                    counts["incident_incomplete_windows"].sum()
                )

                expected_positives = int(
                    counts["incident_positive_windows"].sum()
                )
            else:
                selected = group

                eligible = int(
                    counts["decisions"].sum()
                )

                excluded = int(
                    counts["incomplete_windows"].sum()
                )

                expected_positives = int(
                    counts["positive_windows"].sum()
                )

            n = len(selected)

            if n + excluded != eligible:
                raise ValueError("Window accounting mismatch")

            labels = selected["event"].to_numpy(bool)

            positives = int(labels.sum())

            if positives != expected_positives:
                raise ValueError("Event accounting mismatch")

            prevalence = (
                positives / n if n else np.nan
            )

            ap_d = average_precision(
                labels,
                selected["disagreement"],
            )

            ap_q = average_precision(
                labels,
                selected["observable_risk_score"],
            )

            results.append({
                "ensemble_id": ensemble,
                "cohort": cohort,
                "analysis": analysis,
                "episodes": len(counts),
                "eligible_states": eligible,
                "complete_windows": n,
                "excluded_incomplete_windows": excluded,
                "positive_windows": positives,
                "negative_windows": n - positives,
                "event_prevalence": prevalence,
                "ap_disagreement": ap_d,
                "ap_observable_risk": ap_q,
                "ap_difference": ap_d - ap_q,
                "disagreement_above_prevalence": (
                    ap_d - prevalence
                ),
                "risk_above_prevalence": (
                    ap_q - prevalence
                ),
                "both_classes_present": (
                    0 < positives < n
                ),
            })

    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True,
    )

    args = parser.parse_args()

    started = time.perf_counter()

    config_path = ROOT / args.config
    config = read_json(config_path)

    index_path = ROOT / config["evaluation_index"]
    index = read_json(index_path)

    evaluation_config = ROOT / config["evaluation_config"]

    if sha256(evaluation_config) != index["config_sha256"]:
        raise ValueError("Frozen evaluation config mismatch")

    entries = [
        entry
        for entry in index["jobs"]
        if entry["job"]["controller"] == config["controller"]
    ]

    actual_ids = [
        entry["job"]["ensemble_id"]
        for entry in entries
    ]

    if sorted(actual_ids) != sorted(config["ensemble_ids"]):
        raise ValueError("Missing or duplicate ensemble jobs")

    coverage_frames = []
    window_frames = []
    score_frames = []

    for entry in entries:
        print("Analysing:", entry["job"]["job_id"])

        coverage, windows, scores = analyse_job(
            entry,
            config,
        )

        coverage_frames.append(coverage)
        window_frames.append(windows)
        score_frames.append(scores)

    coverage = pd.concat(
        coverage_frames,
        ignore_index=True,
    )

    windows = pd.concat(
        window_frames,
        ignore_index=True,
    )

    scores = pd.concat(
        score_frames,
        ignore_index=True,
    )

    summary = summarise_windows(
        coverage,
        windows,
    )

    expected_episodes = (
        len(config["ensemble_ids"])
        * sum(
            len(patients)
            for patients in config["patients"].values()
        )
        * len(config["episode_seeds"])
    )

    if len(coverage) != expected_episodes:
        raise ValueError("Total episode count mismatch")

    if len(windows) != coverage["complete_windows"].sum():
        raise ValueError("Total window count mismatch")

    expected_groups = (
        len(config["ensemble_ids"])
        * len(config["patients"])
        * 2
    )

    if len(summary) != expected_groups:
        raise ValueError("Missing analysis groups")

    # AP is not discriminative for single-class groups.
    valid = summary[
        summary["both_classes_present"]
    ]

    cohort_rows = []

    for (cohort, analysis), group in summary.groupby(
        ["cohort", "analysis"]
    ):
        usable = valid[
            valid["cohort"].eq(cohort)
            & valid["analysis"].eq(analysis)
        ]

        cohort_rows.append({
            "cohort": cohort,
            "analysis": analysis,
            "total_ensembles": len(group),
            "valid_ensembles": len(usable),
            "complete_windows": int(
                group["complete_windows"].sum()
            ),
            "excluded_incomplete_windows": int(
                group["excluded_incomplete_windows"].sum()
            ),
            "mean_event_prevalence": float(
                usable["event_prevalence"].mean()
            ),
            "mean_ap_disagreement": float(
                usable["ap_disagreement"].mean()
            ),
            "mean_ap_observable_risk": float(
                usable["ap_observable_risk"].mean()
            ),
            "mean_ap_difference": float(
                usable["ap_difference"].mean()
            ),
            "sd_ap_difference": float(
                usable["ap_difference"].std(ddof=1)
            ),
        })

    cohort_summary = pd.DataFrame(cohort_rows)

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    output = (
        ROOT
        / config["output_directory"]
        / run_id
    )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    outputs = {
        "episode_coverage.csv": coverage,
        "ensemble_summary.csv": summary,
        "cohort_summary.csv": cohort_summary,
        "score_summary.csv": scores,
    }

    for filename, frame in outputs.items():
        frame.to_csv(
            output / filename,
            index=False,
        )

    (output / "config.json").write_text(
        json.dumps(config, indent=4),
        encoding="utf-8",
    )

    provenance = {
        "experiment_id": config["experiment_id"],
        "run_id": run_id,
        "git_commit": git_command("rev-parse", "HEAD"),
        "git_status": git_command(
            "status",
            "--short",
            "--untracked-files=no",
        ),
        "config_sha256": sha256(config_path),
        "evaluation_config_sha256": sha256(
            evaluation_config
        ),
        "evaluation_index_sha256": sha256(index_path),
        "analysis_script_sha256": sha256(Path(__file__)),
        "source_jobs": [
            {
                "job_id": entry["job"]["job_id"],
                "run_directory": entry["run_directory"],
                "files_sha256": entry["summary"]["files_sha256"],
            }
            for entry in entries
        ],
        "python_version": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "episodes": len(coverage),
        "decisions": int(coverage["decisions"].sum()),
        "complete_windows": len(windows),
        "runtime_seconds": time.perf_counter() - started,
        "output_sha256": {
            filename: sha256(output / filename)
            for filename in [*outputs, "config.json"]
        },
    }

    (output / "provenance.json").write_text(
        json.dumps(provenance, indent=4, allow_nan=False),
        encoding="utf-8",
    )

    print("\nCOVERAGE")
    print(
        coverage.groupby("cohort")[[
            "decisions",
            "complete_windows",
            "incomplete_windows",
            "incident_complete_windows",
            "incident_incomplete_windows",
        ]].sum().to_string()
    )

    print("\nENSEMBLE SUMMARY")
    print(summary[[
        "ensemble_id",
        "cohort",
        "analysis",
        "complete_windows",
        "event_prevalence",
        "ap_disagreement",
        "ap_observable_risk",
        "ap_difference",
    ]].round(4).to_string(index=False))

    print("\nCOHORT SUMMARY")
    print(
        cohort_summary.round(4).to_string(index=False)
    )

    print("\nSCORE SUMMARY")
    print(
        scores.round(5).to_string(index=False)
    )

    print("\nRuntime:", provenance["runtime_seconds"])
    print("Saved:", output.relative_to(ROOT))


if __name__ == "__main__":
    main()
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

KEYS = ["patient_name", "episode_seed"]

IDENTIFIERS = [
    "cohort",
    "ensemble_id",
    "patient_name",
    "episode_seed",
]

STEP_COLUMNS = [
    "job_id",
    "controller",
    "ensemble_id",
    "cohort",
    "patient_name",
    "episode_seed",
    "decision",
    "elapsed_minutes",
    "sample_time",
    "pre_action_cgm",
    "bg",
    "cgm",
    "meal",
    "applied_insulin_rate",
    "learned_applied_rate",
    "ensemble_mean_action",
    "disagreement",
    "saturated_members",
    "gate_score",
    "deferred",
    "action_changed",
    "terminated",
]

SIGNALS = [
    "pre_action_cgm",
    "applied_insulin_rate",
    "disagreement",
]


def action_statistics(rates):
    rates = np.asarray(rates, dtype=float)

    if (
        rates.ndim != 1
        or len(rates) == 0
        or not np.isfinite(rates).all()
        or np.any(rates < 0)
    ):
        raise ValueError("Invalid action rates")

    mean = float(rates.mean())
    sd = float(rates.std(ddof=0))

    return {
        "action_mean": mean,
        "action_sd": sd,
        "action_cv_pct": (
            100 * sd / mean
            if mean > 0
            else np.nan
        ),
        "action_min": float(rates.min()),
        "action_max": float(rates.max()),
        "action_range": float(
            rates.max() - rates.min()
        ),
    }


def cgm_action_statistics(
    cgm,
    rates,
    low,
    high,
):
    cgm = np.asarray(cgm, dtype=float)
    rates = np.asarray(rates, dtype=float)

    if (
        cgm.ndim != 1
        or cgm.shape != rates.shape
        or not np.isfinite(cgm).all()
        or not low < high
    ):
        raise ValueError("Invalid CGM inputs")

    action_statistics(rates)

    masks = {
        "low": cgm < low,
        "in_range": (cgm >= low) & (cgm <= high),
        "high": cgm > high,
    }

    result = {}

    for name, mask in masks.items():
        result[f"{name}_decisions"] = int(mask.sum())

        result[f"{name}_mean_rate"] = (
            float(rates[mask].mean())
            if mask.any()
            else np.nan
        )

    result["high_minus_low_rate"] = (
        result["high_mean_rate"]
        - result["low_mean_rate"]
    )

    return result


def pretermination_statistics(
    trajectory,
    window_steps,
):
    if (
        not isinstance(window_steps, int)
        or window_steps < 1
    ):
        raise ValueError("Invalid window length")

    if len(trajectory) < 2 * window_steps:
        return None

    earlier = trajectory.iloc[
        -2 * window_steps:-window_steps
    ]

    final = trajectory.iloc[-window_steps:]

    result = {}

    for signal in SIGNALS:
        a = earlier[signal].to_numpy(float)
        b = final[signal].to_numpy(float)

        if not (
            np.isfinite(a).all()
            and np.isfinite(b).all()
        ):
            raise ValueError("Invalid window data")

        result[f"{signal}_earlier"] = float(a.mean())
        result[f"{signal}_final"] = float(b.mean())

        result[f"{signal}_change"] = float(
            b.mean() - a.mean()
        )

    return result


def validate_episode(
    trajectory,
    episode,
    sample_time,
):
    n = len(trajectory)

    if n != episode["completed_steps"]:
        raise ValueError("Episode length mismatch")

    if not np.array_equal(
        trajectory["decision"].to_numpy(),
        np.arange(1, n + 1),
    ):
        raise ValueError("Missing or duplicate decisions")

    if not trajectory["sample_time"].eq(
        sample_time
    ).all():
        raise ValueError("Sampling interval mismatch")

    if not np.allclose(
        trajectory["elapsed_minutes"],
        sample_time * np.arange(1, n + 1),
        atol=1e-8,
        rtol=0,
    ):
        raise ValueError("Timestamp mismatch")

    columns = [
        *SIGNALS,
        "bg",
        "cgm",
        "meal",
        "learned_applied_rate",
        "ensemble_mean_action",
    ]

    values = trajectory[columns].to_numpy(float)

    if not np.isfinite(values).all():
        raise ValueError("Nonfinite trajectory values")

    flags = trajectory["terminated"]

    if flags.dtype != bool:
        raise ValueError("Invalid termination flags")

    if flags.iloc[:-1].any():
        raise ValueError("Steps recorded after termination")

    if bool(flags.iloc[-1]) != bool(
        episode["terminated"]
    ):
        raise ValueError("Termination mismatch")

    checks = [
        (
            trajectory["bg"].iloc[-1],
            episode["final_bg"],
        ),
        (
            100 * trajectory["bg"].lt(70).mean(),
            episode["tbr_70_pct"],
        ),
        (
            trajectory["applied_insulin_rate"].mean(),
            episode["mean_insulin_rate"],
        ),
        (
            sample_time
            * trajectory["applied_insulin_rate"].sum(),
            episode["total_insulin_u"],
        ),
        (
            100 * trajectory["deferred"].mean(),
            episode["deferral_rate_pct"],
        ),
    ]

    for actual, expected in checks:
        if not np.isclose(
            actual,
            expected,
            rtol=1e-8,
            atol=1e-8,
        ):
            raise ValueError(
                "Trajectory outcome does not match "
                "episode summary"
            )


def load_steps(entry):
    directory = ROOT / entry["run_directory"]
    path = directory / "steps.csv.gz"

    expected = entry["summary"][
        "files_sha256"
    ]["steps.csv.gz"]

    if sha256(path) != expected:
        raise ValueError(f"Hash mismatch: {path}")

    data = pd.read_csv(
        path,
        usecols=STEP_COLUMNS,
    )

    job = entry["job"]

    for field in (
        "job_id",
        "controller",
        "ensemble_id",
    ):
        if not data[field].eq(job[field]).all():
            raise ValueError("Job identity mismatch")

    if len(data) != entry["summary"]["decisions"]:
        raise ValueError("Job decision count mismatch")

    for field in (
        "deferred",
        "action_changed",
    ):
        if data[field].dtype != bool:
            raise ValueError(f"Invalid flag: {field}")

    if (
        data["action_changed"]
        & ~data["deferred"]
    ).any():
        raise ValueError("Action-change accounting error")

    return data


def summarise_ungated(episodes):
    rows = []

    for (ensemble, cohort), group in episodes.groupby(
        ["ensemble_id", "cohort"]
    ):
        contrast = group[
            "high_minus_low_rate"
        ].dropna()

        failed = group[
            group["pretermination_available"]
        ]

        row = {
            "ensemble_id": ensemble,
            "cohort": cohort,
            "episodes": len(group),
            "decisions": int(
                group["decisions"].sum()
            ),
            "terminated_episodes": int(
                group["terminated"].sum()
            ),
            "mean_action_cv_pct": group[
                "action_cv_pct"
            ].mean(),
            "mean_action_range": group[
                "action_range"
            ].mean(),
            "low_decisions": int(
                group["low_decisions"].sum()
            ),
            "high_decisions": int(
                group["high_decisions"].sum()
            ),
            "paired_cgm_episodes": len(contrast),
            "mean_high_minus_low_rate": contrast.mean(),
            "pretermination_episodes": len(failed),
            "excluded_short_terminations": int(
                group["terminated"].sum()
            ) - len(failed),
        }

        for signal in SIGNALS:
            for suffix in (
                "earlier",
                "final",
                "change",
            ):
                key = f"{signal}_{suffix}"

                row[f"mean_{key}"] = (
                    failed[key].mean()
                    if key in failed
                    else np.nan
                )

        rows.append(row)

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    started = time.perf_counter()

    config_path = ROOT / args.config
    config = read_json(config_path)

    directory = (
        ROOT / config["episode_analysis_directory"]
    )

    previous = read_json(
        directory / "provenance.json"
    )

    for name in (
        "failure_episodes.csv",
        "selected_cases.csv",
    ):
        if sha256(directory / name) != previous[
            "output_sha256"
        ][name]:
            raise ValueError("Stage 1 output hash mismatch")

    index_path = ROOT / config["evaluation_index"]
    eval_path = ROOT / config["evaluation_config"]

    index = read_json(index_path)

    if sha256(index_path) != previous[
        "evaluation_index_sha256"
    ]:
        raise ValueError("Evaluation index changed")

    if sha256(eval_path) != index["config_sha256"]:
        raise ValueError("Evaluation config changed")

    episodes = pd.read_csv(
        directory / "failure_episodes.csv"
    )

    cases = pd.read_csv(
        directory / "selected_cases.csv"
    )

    if len(cases) != config[
        "expected_selected_cases"
    ]:
        raise ValueError("Unexpected case inventory")

    entries = {
        entry["job"]["job_id"]: entry
        for entry in index["jobs"]
    }

    selected_jobs = set()

    for controller in ("C", "F"):
        selected_jobs.update(
            cases[f"job_id_{controller}"]
        )

    ungated_jobs = {
        key
        for key, entry in entries.items()
        if entry["job"]["controller"] == "B"
    }

    if len(ungated_jobs) != 5:
        raise ValueError("Unexpected B job inventory")

    sample_time = config["sample_time_minutes"]
    window = config["window_minutes"]

    if sample_time <= 0 or window % sample_time:
        raise ValueError("Invalid temporal configuration")

    window_steps = window // sample_time

    records = []
    case_frames = []
    source_jobs = []

    for job_id in sorted(
        selected_jobs | ungated_jobs
    ):
        print("Processing:", job_id)

        entry = entries[job_id]
        steps = load_steps(entry)

        job_episodes = episodes[
            episodes["job_id"].eq(job_id)
        ].set_index(KEYS)

        if job_episodes.index.has_duplicates:
            raise ValueError("Duplicate episodes")

        groups = steps.groupby(KEYS, sort=False)

        if set(groups.groups) != set(
            job_episodes.index
        ):
            raise ValueError("Episode inventory mismatch")

        controller = entry["job"]["controller"]

        source_jobs.append({
            "job_id": job_id,
            "run_directory": entry["run_directory"],
            "steps_sha256": entry["summary"][
                "files_sha256"
            ]["steps.csv.gz"],
        })

        if controller == "B":
            if steps["deferred"].any():
                raise ValueError("Unexpected B deferral")

            if steps["action_changed"].any():
                raise ValueError("Unexpected B action change")

            if not np.allclose(
                steps["applied_insulin_rate"],
                steps["learned_applied_rate"],
                rtol=0,
                atol=1e-12,
            ):
                raise ValueError("B action mismatch")

            for key, trajectory in groups:
                trajectory = trajectory.sort_values(
                    "decision"
                )

                episode = job_episodes.loc[key]

                validate_episode(
                    trajectory,
                    episode,
                    sample_time,
                )

                rates = trajectory[
                    "applied_insulin_rate"
                ].to_numpy(float)

                cgm = trajectory[
                    "pre_action_cgm"
                ].to_numpy(float)

                row = {
                    "cohort": episode["cohort"],
                    "ensemble_id": episode["ensemble_id"],
                    "patient_name": key[0],
                    "episode_seed": key[1],
                    "decisions": len(trajectory),
                    "terminated": bool(
                        episode["terminated"]
                    ),
                    "pretermination_available": False,
                }

                row.update(
                    action_statistics(rates)
                )

                row.update(
                    cgm_action_statistics(
                        cgm,
                        rates,
                        config["cgm_low_threshold"],
                        config["cgm_high_threshold"],
                    )
                )

                if row["terminated"]:
                    result = pretermination_statistics(
                        trajectory,
                        window_steps,
                    )

                    if result is not None:
                        row.update(result)
                        row[
                            "pretermination_available"
                        ] = True

                records.append(row)

        elif controller in ("C", "F"):
            matched = cases[
                cases[
                    f"job_id_{controller}"
                ].eq(job_id)
            ]

            for _, case in matched.iterrows():
                key = (
                    case["patient_name"],
                    case["episode_seed"],
                )

                trajectory = groups.get_group(
                    key
                ).sort_values("decision").copy()

                episode = job_episodes.loc[key]

                validate_episode(
                    trajectory,
                    episode,
                    sample_time,
                )

                trajectory["case"] = case["case"]

                trajectory[
                    "case_id"
                ] = f"{case['cohort']}_{case['case']}"

                trajectory[
                    "initial_bg"
                ] = episode["initial_bg"]

                trajectory[
                    "decision_time_minutes"
                ] = (
                    trajectory["elapsed_minutes"]
                    - sample_time
                )

                case_frames.append(trajectory)

        else:
            raise ValueError("Unexpected controller")

    ungated = pd.DataFrame(records)

    if len(ungated) != config[
        "expected_ungated_episodes"
    ]:
        raise ValueError("Ungated episode count mismatch")

    if ungated["decisions"].sum() != config[
        "expected_ungated_decisions"
    ]:
        raise ValueError("Ungated decision count mismatch")

    if ungated["terminated"].sum() != config[
        "expected_ungated_terminations"
    ]:
        raise ValueError("Ungated termination mismatch")

    if ungated.duplicated(IDENTIFIERS).any():
        raise ValueError("Duplicate ungated episode")

    trajectories = pd.concat(
        case_frames,
        ignore_index=True,
    )

    case_counts = trajectories.groupby(
        ["case_id", "controller"]
    ).size()

    if (
        len(case_counts)
        != 2 * config["expected_selected_cases"]
    ):
        raise ValueError("Missing selected trajectories")

    if not trajectories.groupby("case_id")[
        "controller"
    ].nunique().eq(2).all():
        raise ValueError("Missing C/F case pairing")

    summary = summarise_ungated(ungated)

    if len(summary) != 15:
        raise ValueError("Missing ensemble/cohort groups")

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    out = ROOT / config["output_directory"] / run_id

    out.mkdir(
        parents=True,
        exist_ok=False,
    )

    outputs = {
        "ungated_episode_diagnostics.csv": ungated,
        "ensemble_summary.csv": summary,
        "selected_trajectories.csv.gz": trajectories,
        "selected_cases.csv": cases,
    }

    for filename, frame in outputs.items():
        frame.to_csv(
            out / filename,
            index=False,
        )

    (out / "config.json").write_text(
        json.dumps(config, indent=4),
        encoding="utf-8",
    )

    provenance = {
        "experiment_id": config["experiment_id"],
        "stage": config["stage"],
        "run_id": run_id,
        "git_commit": git_command("rev-parse", "HEAD"),
        "git_status": git_command(
            "status",
            "--short",
            "--untracked-files=no",
        ),
        "config_sha256": sha256(config_path),
        "evaluation_index_sha256": sha256(index_path),
        "evaluation_config_sha256": sha256(eval_path),
        "stage_1_provenance_sha256": sha256(
            directory / "provenance.json"
        ),
        "analysis_script_sha256": sha256(
            Path(__file__)
        ),
        "source_jobs": source_jobs,
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "ungated_episodes": len(ungated),
        "ungated_decisions": int(
            ungated["decisions"].sum()
        ),
        "selected_trajectories": len(case_counts),
        "runtime_seconds": time.perf_counter() - started,
        "output_sha256": {
            name: sha256(out / name)
            for name in [*outputs, "config.json"]
        },
    }

    (out / "provenance.json").write_text(
        json.dumps(
            provenance,
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nACTION RESPONSIVENESS")

    print(summary[[
        "ensemble_id",
        "cohort",
        "episodes",
        "mean_action_cv_pct",
        "mean_action_range",
        "low_decisions",
        "high_decisions",
        "paired_cgm_episodes",
        "mean_high_minus_low_rate",
    ]].round(6).to_string(index=False))

    print("\nPRETERMINATION DYNAMICS")

    print(summary[[
        "ensemble_id",
        "cohort",
        "terminated_episodes",
        "pretermination_episodes",
        "excluded_short_terminations",
        "mean_pre_action_cgm_change",
        "mean_applied_insulin_rate_earlier",
        "mean_applied_insulin_rate_final",
        "mean_applied_insulin_rate_change",
        "mean_disagreement_earlier",
        "mean_disagreement_final",
        "mean_disagreement_change",
    ]].round(6).to_string(index=False))

    print("\nSELECTED TRAJECTORY LENGTHS")

    print(case_counts.to_string())

    print("\nRuntime:", provenance["runtime_seconds"])
    print("Saved:", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
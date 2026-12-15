import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/exp_3_heldout.json"
INDEX = ROOT / "results/processed/EXP-3/evaluation_index.json"
SYSTEMS = {
    "disagreement": "C",
    "random": "F",
    "observable_risk": "G",
}

METRICS = [
    "tir_pct",
    "tbr_70_pct",
    "tbr_54_pct",
    "tar_180_pct",
    "tar_250_pct",
    "completion_pct",
    "termination_pct",
    "tbr_70_lower_pct",
    "tbr_70_upper_pct",
    "tir_lower_pct",
    "tir_upper_pct",
    "deferral_rate_pct",
    "action_changed_rate_pct",
    "total_insulin_u",
    "mean_bg",
    "cv_bg_pct",
]

KEYS = [
    "ensemble_id",
    "cohort",
    "patient_name",
    "episode_seed",
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_episodes(config, index):
    if digest(CONFIG) != index["config_sha256"]:
        raise ValueError("Frozen config hash mismatch")

    expected_jobs = {
        j["job_id"]: j for j in config["jobs"]
    }

    indexed_jobs = {
        r["job"]["job_id"]: r["job"]
        for r in index["jobs"]
    }

    if indexed_jobs != expected_jobs:
        raise ValueError("Evaluation job mismatch")

    if len(index["jobs"]) != 59:
        raise ValueError("Expected 59 unique jobs")

    patients = {
        patient: cohort
        for cohort, members in config["cohorts"].items()
        for patient in members
    }

    expected_pairs = {
        (patient, seed)
        for patient in patients
        for seed in config["episode_seeds"]
    }

    frames = []

    for record in index["jobs"]:
        job = record["job"]
        directory = ROOT / record["run_directory"]
        path = directory / "episodes.csv"

        if read(directory / "status.json")["status"] != "completed":
            raise ValueError("Incomplete job")

        expected_hash = record["summary"][
            "files_sha256"
        ]["episodes.csv"]

        if digest(path) != expected_hash:
            raise ValueError(f"Changed file: {path}")

        df = pd.read_csv(path)

        pairs = set(zip(
            df["patient_name"],
            df["episode_seed"],
        ))

        if len(df) != len(expected_pairs):
            raise ValueError("Incorrect episode count")

        if pairs != expected_pairs:
            raise ValueError("Missing or duplicate pairs")

        if not df["job_id"].eq(job["job_id"]).all():
            raise ValueError("Incorrect job identity")

        if not df["controller"].eq(job["controller"]).all():
            raise ValueError("Incorrect controller")

        if not df["cohort"].eq(
            df["patient_name"].map(patients)
        ).all():
            raise ValueError("Incorrect cohort")

        df["ensemble_id"] = (
            job["ensemble_id"] or "reference"
        )

        for name in ("terminated", "truncated"):
            flags = (
                df[name].astype(str).str.lower()
                .map({
                    "true": True,
                    "false": False,
                    "1": True,
                    "0": False,
                })
            )

            if flags.isna().any():
                raise ValueError("Invalid ending flag")

            df[name] = flags.astype(bool)

        if (df["terminated"] == df["truncated"]).any():
            raise ValueError("Invalid episode ending")

        if not df["completed_steps"].between(1, 480).all():
            raise ValueError("Invalid episode length")

        if not df.loc[
            df["truncated"], "completed_steps"
        ].eq(480).all():
            raise ValueError("Incomplete truncated episode")

        if df["terminated"].sum() != record["summary"]["terminated"]:
            raise ValueError("Termination total mismatch")

        if df["completed_steps"].sum() != record["summary"]["decisions"]:
            raise ValueError("Decision total mismatch")

        df["termination_pct"] = (
            df["terminated"].astype(float) * 100
        )

        if not np.allclose(
            df["completion_pct"],
            100 * df["completed_steps"] / 480,
        ):
            raise ValueError("Completion mismatch")

        if not np.allclose(
            df["tir_pct"]
            + df["tbr_70_pct"]
            + df["tar_180_pct"],
            100,
        ):
            raise ValueError("Glucose range accounting mismatch")

        frames.append(df)

    data = pd.concat(frames, ignore_index=True)

    if len(data) != index["episodes"]:
        raise ValueError("Total episode count mismatch")

    if data["completed_steps"].sum() != index["decisions"]:
        raise ValueError("Total decision mismatch")

    if data["terminated"].sum() != index["terminated"]:
        raise ValueError("Total termination mismatch")

    required = [
        m for m in METRICS
        if m not in (
            "deferral_rate_pct",
            "action_changed_rate_pct",
        )
    ]

    if not np.isfinite(data[required].to_numpy(float)).all():
        raise ValueError("Invalid outcome values")

    return data

def select_primary(data, config):
    target = config["primary_target_pct"]

    selected = [
        row for row in config["operating_points"]
        if row["target_rate_pct"] == target
    ]

    if len(selected) != 15:
        raise ValueError("Unexpected operating-point count")

    jobs = {
        f"{row['ensemble_id']}_{row['candidate_id']}"
        for row in selected
    }

    primary = data[
        data["controller"].isin(["A", "B", "D"])
        | data["job_id"].isin(jobs)
    ].copy()

    expected = {
        "A": 1100,
        "B": 1100,
        "C": 1100,
        "F": 1100,
        "G": 1100,
        "D": 220,
    }

    if primary.groupby("controller").size().to_dict() != expected:
        raise ValueError("Incorrect primary condition counts")

    return primary


def crossed_bootstrap(matrix, replicates, seed):
    matrix = np.asarray(matrix, dtype=float)

    if matrix.ndim != 2:
        raise ValueError("Expected ensemble-patient matrix")

    if not np.isfinite(matrix).all():
        raise ValueError("Missing paired outcomes")

    rng = np.random.default_rng(seed)
    ne, npat = matrix.shape

    ensemble_indices = rng.integers(
        ne, size=(replicates, ne)
    )

    patient_indices = rng.integers(
        npat, size=(replicates, npat)
    )

    samples = matrix[
        ensemble_indices[:, :, None],
        patient_indices[:, None, :],
    ].mean(axis=(1, 2))

    return np.quantile(samples, [0.025, 0.975])


def paired_contrast(primary, left, right, config):
    a = primary[primary["controller"] == left]
    b = primary[primary["controller"] == right]

    pairs = a.merge(
        b,
        on=KEYS,
        suffixes=("_left", "_right"),
        validate="one_to_one",
    )

    if len(pairs) != 1100:
        raise ValueError("Incomplete paired comparison")

    outcomes = [
        "tbr_70_pct",
        "tbr_54_pct",
        "tir_pct",
        "tar_180_pct",
        "tar_250_pct",
        "completion_pct",
        "termination_pct",
        "deferral_rate_pct",
    ]

    differences = pairs[KEYS].copy()

    for name in outcomes:
        differences[name + "_diff"] = (
            pairs[name + "_left"]
            - pairs[name + "_right"]
        )

    differences["tbr70_sensitivity_lower"] = (
        pairs["tbr_70_lower_pct_left"]
        - pairs["tbr_70_upper_pct_right"]
    )

    differences["tbr70_sensitivity_upper"] = (
        pairs["tbr_70_upper_pct_left"]
        - pairs["tbr_70_lower_pct_right"]
    )

    patient_means = differences.groupby(
        ["cohort", "ensemble_id", "patient_name"],
        as_index=False,
    ).mean(numeric_only=True)

    patient_means = patient_means.drop(
        columns="episode_seed"
    )

    patient_means["contrast"] = f"{left}-{right}"
    result = []

    for cohort, group in patient_means.groupby("cohort"):
        matrix = group.pivot(
            index="ensemble_id",
            columns="patient_name",
            values="tbr_70_pct_diff",
        )

        expected_shape = (
            5, len(config["cohorts"][cohort])
        )

        if matrix.shape != expected_shape:
            raise ValueError("Incomplete bootstrap matrix")

        row = {
            "contrast": f"{left}-{right}",
            "cohort": cohort,
            "ensembles": matrix.shape[0],
            "patients": matrix.shape[1],
        }

        row.update(
            group.select_dtypes("number")
            .mean().to_dict()
        )

        row["ci_lower"] = np.nan
        row["ci_upper"] = np.nan

        if cohort != "adult":
            low, high = crossed_bootstrap(
                matrix.to_numpy(),
                config["analysis"]["bootstrap_replicates"],
                config["analysis"]["bootstrap_seed"],
            )

            row["ci_lower"] = float(low)
            row["ci_upper"] = float(high)

        rates = group.groupby("ensemble_id")[
            "deferral_rate_pct_diff"
        ].mean()

        row["ensembles_within_rate_tolerance"] = (
            int(
                (rates.abs()
                 <= config["rate_tolerance_pp"]).sum()
            )
            if left == "C" and right in ("F", "G")
            else np.nan
        )

        result.append(row)

    return pd.DataFrame(result), patient_means


def main():
    config = read(CONFIG)
    index = read(INDEX)

    data = load_episodes(config, index)
    primary = select_primary(data, config)

    candidates = data.groupby(
        [
            "cohort",
            "ensemble_id",
            "controller",
            "candidate_id",
            "job_id",
        ],
        as_index=False,
        dropna=False,
    )[METRICS].mean()

    ensemble_summary = primary.groupby(
        ["cohort", "ensemble_id", "controller"],
        as_index=False,
    )[METRICS].mean()

    cohort_summary = ensemble_summary.groupby(
        ["cohort", "controller"],
        as_index=False,
    )[METRICS].mean()

    results = []
    patient_results = []

    for left, right in [
        ("C", "F"),
        ("C", "B"),
        ("C", "G"),
        ("B", "A"),
    ]:
        result, patients = paired_contrast(
            primary, left, right, config
        )

        results.append(result)
        patient_results.append(patients)

    contrasts = pd.concat(results, ignore_index=True)

    patients = pd.concat(
        patient_results, ignore_index=True
    )

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    out = (
        ROOT / "results/processed/EXP-4"
        / "primary" / run_id
    )

    out.mkdir(parents=True, exist_ok=False)

    tables = {
        "all_episodes.csv": data,
        "primary_episodes.csv": primary,
        "candidate_cohort_summary.csv": candidates,
        "ensemble_summary.csv": ensemble_summary,
        "cohort_summary.csv": cohort_summary,
        "paired_contrasts.csv": contrasts,
        "patient_contrasts.csv": patients,
    }

    for name, table in tables.items():
        table.to_csv(out / name, index=False)

    provenance = {
        "config_sha256": digest(CONFIG),
        "evaluation_index_sha256": digest(INDEX),
        "analysis_script_sha256": digest(Path(__file__)),
        "bootstrap_seed": config["analysis"]["bootstrap_seed"],
        "bootstrap_replicates": config["analysis"][
            "bootstrap_replicates"
        ],
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "episodes": len(data),
        "primary_episodes": len(primary),
    }

    (out / "provenance.json").write_text(
        json.dumps(provenance, indent=4),
        encoding="utf-8",
    )

    print("\nData integrity checks PASSED")

    print("\nPRIMARY COHORT OUTCOMES")
    print(
        cohort_summary[[
            "cohort",
            "controller",
            "tir_pct",
            "tbr_70_pct",
            "tbr_54_pct",
            "termination_pct",
            "completion_pct",
            "deferral_rate_pct",
        ]].round(4).to_string(index=False)
    )

    print("\nPAIRED CONTRASTS")
    print(
        contrasts[[
            "contrast",
            "cohort",
            "tbr_70_pct_diff",
            "ci_lower",
            "ci_upper",
            "deferral_rate_pct_diff",
            "termination_pct_diff",
            "completion_pct_diff",
            "tbr70_sensitivity_lower",
            "tbr70_sensitivity_upper",
        ]].round(4).to_string(index=False)
    )

    print("\nRATE MATCHING")
    print(
        contrasts[
            contrasts["contrast"].isin(["C-F", "C-G"])
        ][[
            "contrast",
            "cohort",
            "ensembles_within_rate_tolerance",
        ]].to_string(index=False)
    )

    print("\nSaved:", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
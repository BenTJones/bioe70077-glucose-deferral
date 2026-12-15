import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.analyse_heldout import (
    CONFIG,
    INDEX,
    read,
    load_episodes,
)

ROOT = Path(__file__).resolve().parents[1]
OUTCOMES = [
    "tbr_70_pct",
    "tbr_54_pct",
    "tir_pct",
    "termination_pct",
    "completion_pct",
]

def interpolate_match(rates, values, target):
    rates = np.asarray(rates, dtype=float)
    values = np.asarray(values, dtype=float)

    if len(rates) < 2:
        return None, "insufficient_points"

    if not np.isfinite(rates).all():
        return None, "invalid_rates"

    if not np.isfinite(values).all():
        return None, "invalid_outcomes"

    if np.any(np.diff(rates) <= 0):
        return None, "nonmonotonic_or_duplicate"

    if target < rates[0] or target > rates[-1]:
        return None, "outside_common_support"

    result = float(np.interp(target, rates, values))

    return result, "matched"

def main():
    config = read(CONFIG)
    index = read(INDEX)

    data = load_episodes(config, index)

    jobs = pd.DataFrame(config["jobs"])[[
        "job_id",
        "gate_parameter",
    ]]

    primary_ids = {
        f"{r['ensemble_id']}_{r['candidate_id']}"
        for r in config["operating_points"]
        if r["target_rate_pct"] == config["primary_target_pct"]
        and r["gate_type"] == "disagreement"
    }

    gated = data[
        data["controller"].isin(["C", "F", "G"])
    ].copy()

    metrics = ["deferral_rate_pct"] + OUTCOMES

    summary = gated.groupby(
        [
            "cohort",
            "ensemble_id",
            "controller",
            "candidate_id",
            "job_id",
        ],
        as_index=False,
    )[metrics].mean()

    summary = summary.merge(
        jobs,
        on="job_id",
        validate="many_to_one",
    )

    results = []

    for (cohort, ensemble), group in summary.groupby(
        ["cohort", "ensemble_id"]
    ):
        disagreement = group[
            group["controller"] == "C"
        ]

        for comparator in ("F", "G"):
            control = group[
                group["controller"] == comparator
            ].sort_values(
                "gate_parameter",
                ascending=(comparator == "F"),
            )

            rates = control[
                "deferral_rate_pct"
            ].to_numpy(float)

            for _, c in disagreement.iterrows():
                target = float(c["deferral_rate_pct"])

                row = {
                    "cohort": cohort,
                    "ensemble_id": ensemble,
                    "contrast": f"C-{comparator}",
                    "candidate_id": c["candidate_id"],
                    "primary": c["job_id"] in primary_ids,
                    "disagreement_rate_pct": target,
                    "support_min_pct": float(rates.min()),
                    "support_max_pct": float(rates.max()),
                }

                for metric in OUTCOMES:
                    matched, status = interpolate_match(
                        rates,
                        control[metric].to_numpy(float),
                        target,
                    )

                    row["status"] = status
                    row[f"C_{metric}"] = float(c[metric])

                    row[f"matched_{metric}"] = (
                        matched
                        if matched is not None
                        else np.nan
                    )

                    row[f"diff_{metric}"] = (
                        float(c[metric]) - matched
                        if matched is not None
                        else np.nan
                    )

                results.append(row)

    result = pd.DataFrame(results)

    assert len(result) == 90

    primary = result[result["primary"]].copy()

    assert len(primary) == 30

    primary["matched"] = primary["status"].eq("matched")

    coverage = primary.groupby(
        ["cohort", "contrast"],
        as_index=False,
    ).agg(
        total_ensembles=("ensemble_id", "size"),
        matched_ensembles=("matched", "sum"),
    )

    matched = primary[primary["matched"]]

    effect_columns = [
        f"diff_{metric}" for metric in OUTCOMES
    ]

    effects = matched.groupby(
        ["cohort", "contrast"],
        as_index=False,
    )[effect_columns].mean()

    primary_summary = coverage.merge(
        effects,
        on=["cohort", "contrast"],
        how="left",
    )

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    out = (
        ROOT / "results/processed/EXP-4"
        / "rate_matching" / run_id
    )

    out.mkdir(parents=True, exist_ok=False)

    summary.to_csv(
        out / "candidate_outcomes.csv",
        index=False,
    )

    result.to_csv(
        out / "all_matches.csv",
        index=False,
    )

    primary.to_csv(
        out / "primary_matches.csv",
        index=False,
    )

    primary_summary.to_csv(
        out / "primary_summary.csv",
        index=False,
    )

    provenance = {
        "config_sha256": hashlib.sha256(
            CONFIG.read_bytes()
        ).hexdigest(),
        "evaluation_index_sha256": hashlib.sha256(
            INDEX.read_bytes()
        ).hexdigest(),
        "analysis_script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "method": "strict_monotonic_piecewise_linear",
        "extrapolation": False,
        "descriptive_only": True,
    }

    (out / "provenance.json").write_text(
        json.dumps(provenance, indent=4),
        encoding="utf-8",
    )

    print("\nPRIMARY MATCH DETAILS")

    print(primary[[
        "cohort",
        "ensemble_id",
        "contrast",
        "disagreement_rate_pct",
        "support_min_pct",
        "support_max_pct",
        "status",
        "diff_tbr_70_pct",
    ]].round(4).to_string(index=False))

    print("\nPRIMARY MATCHED SUMMARY")

    print(
        primary_summary.round(4)
        .to_string(index=False)
    )

    print("\nMATCH STATUS COUNTS")

    print(result.groupby([
        "cohort",
        "contrast",
        "status",
    ]).size().to_string())

    print("\nSaved:", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
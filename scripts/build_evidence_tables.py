
"""Generate numerical evidence tables from frozen publication sources."""
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.publication_utils import (
    ROOT,
    CONFIG_PATH,
    MANIFEST_PATH,
    check,
    git_output,
    load_publication,
    read_source_csv,
    sha256,
)


OUTPUT = ROOT / "results/processed/PUBLICATION/tables"

COHORTS = ["adult", "adolescent", "child"]
CONTROLLERS = ["A", "B", "C", "D", "F", "G"]

METRICS = [
    "tir_pct",
    "tbr_70_pct",
    "tbr_54_pct",
    "tar_180_pct",
    "tar_250_pct",
    "completion_pct",
    "termination_pct",
    "deferral_rate_pct",
]

RECOVERY_METRICS = [
    "delta_tir_pct",
    "delta_tbr_70_pct",
    "delta_tbr_54_pct",
    "delta_tar_180_pct",
    "delta_tar_250_pct",
    "delta_completion_pct",
    "delta_terminations",
]


def verify_record(record):
    path = ROOT / record["path"]

    check(path.is_file(), f"Missing source: {path}")

    check(
        path.stat().st_size == record["bytes"],
        f"Size mismatch: {path}",
    )

    check(
        sha256(path) == record["sha256"],
        f"Hash mismatch: {path}",
    )

    return path


def verify_sources(manifest):
    records = []

    for directory in manifest["directories"].values():
        records.extend(directory["files"])

    individual = manifest["individual_files"]

    if isinstance(individual, dict):
        records.extend(individual.values())
    else:
        records.extend(individual)

    hashes = {}

    for record in records:
        path = verify_record(record)
        relative = path.relative_to(ROOT).as_posix()
        hashes[relative] = record["sha256"]

    print(f"Verified publication sources: {len(hashes)}")

    return hashes


def save_table(frame, name, latex=True):
    check(not frame.empty, f"Empty table: {name}")

    csv_path = OUTPUT / f"{name}.csv"

    frame.to_csv(
        csv_path,
        index=False,
        float_format="%.10g",
    )

    if latex:
        tex_path = OUTPUT / f"{name}.tex"

        tex_path.write_text(
            frame.to_latex(
                index=False,
                escape=True,
                na_rep="--",
                float_format=lambda x: f"{x:.3f}",
            ),
            encoding="utf-8",
        )

    print(f"Saved: {csv_path.relative_to(ROOT)}")


def aggregate_controllers(frame):
    rows = []

    for cohort in COHORTS:
        for controller in CONTROLLERS:
            group = frame.loc[
                (frame["cohort"] == cohort)
                & (frame["controller"] == controller)
            ]

            expected = 1 if controller == "D" else 5

            check(
                len(group) == expected,
                f"Unexpected group size: {cohort}/{controller}",
            )

            check(
                group["ensemble_id"].nunique() == expected,
                f"Duplicate ensemble: {cohort}/{controller}",
            )

            row = {
                "cohort": cohort,
                "controller": controller,
                "n_records": len(group),
            }

            for metric in METRICS:
                values = group[metric]

                row[f"{metric}_mean"] = values.mean()
                row[f"{metric}_sd"] = values.std(ddof=1)

            rows.append(row)

    return pd.DataFrame(rows)


def paired_controller_results(frame):
    rows = []
    individual = []

    for cohort in COHORTS:
        subset = frame.loc[frame["cohort"] == cohort]

        candidate = subset.loc[
            subset["controller"] == "C"
        ].set_index("ensemble_id")

        for comparator in ["B", "F", "G"]:
            control = subset.loc[
                subset["controller"] == comparator
            ].set_index("ensemble_id")

            check(
                set(candidate.index) == set(control.index),
                f"Unpaired ensembles: {cohort}/C-{comparator}",
            )

            check(
                len(candidate) == 5,
                f"Unexpected ensemble count: {cohort}",
            )

            differences = (
                candidate[METRICS] - control[METRICS]
            )

            tbr = differences["tbr_70_pct"]

            check(
                np.isfinite(tbr).all(),
                "Non-finite primary contrast",
            )

            wins = int((tbr < -1e-9).sum())
            losses = int((tbr > 1e-9).sum())
            ties = len(tbr) - wins - losses

            row = {
                "cohort": cohort,
                "contrast": f"C-{comparator}",
                "n_ensembles": len(tbr),
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "win_fraction": wins / len(tbr),
            }

            for metric in METRICS:
                values = differences[metric]

                row[f"{metric}_diff_mean"] = values.mean()
                row[f"{metric}_diff_sd"] = values.std(ddof=1)

            rows.append(row)

            for ensemble_id, values in differences.iterrows():
                individual.append(
                    {
                        "cohort": cohort,
                        "contrast": f"C-{comparator}",
                        "ensemble_id": ensemble_id,
                        **values.to_dict(),
                    }
                )

    return pd.DataFrame(rows), pd.DataFrame(individual)


def primary_table(paired, published):
    rows = []

    for cohort in COHORTS:
        calculated = paired.loc[
            (paired["cohort"] == cohort)
            & (paired["contrast"] == "C-F")
        ]

        original = published.loc[
            (published["cohort"] == cohort)
            & (published["contrast"] == "C-F")
        ]

        check(
            len(calculated) == len(original) == 1,
            f"Missing primary contrast: {cohort}",
        )

        calculated = calculated.iloc[0]
        original = original.iloc[0]

        for metric in [
            "tbr_70_pct",
            "tir_pct",
            "deferral_rate_pct",
        ]:
            check(
                np.isclose(
                    calculated[f"{metric}_diff_mean"],
                    original[f"{metric}_diff"],
                    atol=1e-6,
                    rtol=0,
                ),
                f"Primary contrast mismatch: {cohort}/{metric}",
            )

        rows.append(
            {
                "cohort": cohort,
                "n_ensembles": calculated["n_ensembles"],
                "delta_tbr70_pp": calculated[
                    "tbr_70_pct_diff_mean"
                ],
                "sd_tbr70_pp": calculated[
                    "tbr_70_pct_diff_sd"
                ],
                "delta_deferral_pp": calculated[
                    "deferral_rate_pct_diff_mean"
                ],
                "ci_lower": original["ci_lower"],
                "ci_upper": original["ci_upper"],
                "within_rate_tolerance": original[
                    "ensembles_within_rate_tolerance"
                ],
                "wins": calculated["wins"],
            }
        )

    return pd.DataFrame(rows)


def disagreement_table(frame):
    rows = []

    for (cohort, analysis), group in frame.groupby(
        ["cohort", "analysis"]
    ):
        check(
            len(group) == 5,
            f"Unexpected disagreement group: {cohort}/{analysis}",
        )

        check(
            group["ensemble_id"].nunique() == 5,
            "Duplicate disagreement ensemble",
        )

        rows.append(
            {
                "cohort": cohort,
                "analysis": analysis,
                "n_ensembles": len(group),
                "disagreement_ap_mean": group[
                    "ap_disagreement"
                ].mean(),
                "disagreement_ap_sd": group[
                    "ap_disagreement"
                ].std(ddof=1),
                "observable_ap_mean": group[
                    "ap_observable_risk"
                ].mean(),
                "observable_ap_sd": group[
                    "ap_observable_risk"
                ].std(ddof=1),
                "prevalence_mean": group[
                    "event_prevalence"
                ].mean(),
                "observable_wins": int(
                    (
                        group["ap_observable_risk"]
                        > group["ap_disagreement"]
                    ).sum()
                ),
                "eligible_states": group[
                    "eligible_states"
                ].sum(),
                "complete_windows": group[
                    "complete_windows"
                ].sum(),
                "excluded_windows": group[
                    "excluded_incomplete_windows"
                ].sum(),
            }
        )

    return pd.DataFrame(rows)


def recovery_table(paired, published):
    rows = []

    keys = ["experiment", "control", "candidate"]

    for labels, group in paired.groupby(keys):
        experiment, control, candidate = labels

        check(
            group["training_seed"].is_unique,
            f"Duplicate recovery seed: {labels}",
        )

        original = published.loc[
            (published["experiment"] == experiment)
            & (published["control"] == control)
            & (published["candidate"] == candidate)
        ]

        check(
            len(original) == 1,
            f"Missing recovery summary: {labels}",
        )

        original = original.iloc[0]

        check(
            len(group) == original["paired_seeds"],
            f"Recovery seed count mismatch: {labels}",
        )

        row = {
            "experiment": experiment,
            "control": control,
            "candidate": candidate,
            "paired_seeds": len(group),
        }

        for metric in RECOVERY_METRICS:
            values = group[metric]

            mean = values.mean()
            sd = values.std(ddof=1)

            check(
                np.isclose(
                    mean,
                    original[f"mean_{metric}"],
                    atol=1e-6,
                    rtol=0,
                ),
                f"Recovery effect mismatch: {labels}/{metric}",
            )

            row[f"mean_{metric}"] = mean
            row[f"sd_{metric}"] = sd

        balance = (
            group["delta_tir_pct"]
            + group["delta_tbr_70_pct"]
            + group["delta_tar_180_pct"]
        )

        check(
            np.allclose(balance, 0, atol=1e-6),
            f"Glucose partition mismatch: {labels}",
        )

        rows.append(row)

    return pd.DataFrame(rows)


def main():
    print("PUBLICATION EVIDENCE TABLES\n")

    config, manifest = load_publication()
    source_hashes = verify_sources(manifest)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    def read(source, filename):
        frame, _ = read_source_csv(
            config,
            manifest,
            source,
            filename,
        )
        return frame

    ensemble = read("primary", "ensemble_summary.csv")
    contrasts = read("primary", "paired_contrasts.csv")

    aggregate = aggregate_controllers(ensemble)

    paired, individual = paired_controller_results(
        ensemble
    )

    primary = primary_table(paired, contrasts)

    disagreement = disagreement_table(
        read("disagreement", "ensemble_summary.csv")
    )

    recovery_pairs = read(
        "recovery_summary",
        "recovery_paired_contrasts.csv",
    )

    recovery_published = read(
        "recovery_summary",
        "recovery_effect_summary.csv",
    )

    recovery = recovery_table(
        recovery_pairs,
        recovery_published,
    )

    compute = read(
        "recovery_summary",
        "recovery_compute_summary.csv",
    )

    matching = read(
        "rate_matching",
        "all_matches.csv",
    )

    matching_summary = read(
        "rate_matching",
        "primary_summary.csv",
    )

    save_table(primary, "T2_primary")
    save_table(recovery, "T3_recovery")
    save_table(compute, "T4_recovery_compute")

    save_table(aggregate, "S1_controller_performance")
    save_table(contrasts, "S2_published_contrasts")
    save_table(disagreement, "S3_disagreement")
    save_table(matching_summary, "S4_rate_matching")
    save_table(paired, "S5_paired_performance")
    save_table(recovery_pairs, "S6_recovery_pairs", latex=False)
    save_table(compute, "S7_recovery_compute")

    save_table(
        individual,
        "individual_ensemble_contrasts",
        latex=False,
    )

    save_table(
        matching,
        "rate_matching_full",
        latex=False,
    )

    outputs = {
        path.name: sha256(path)
        for path in sorted(OUTPUT.iterdir())
        if path.suffix in {".csv", ".tex"}
    }

    provenance = {
        "generated_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "git_commit": git_output("rev-parse", "HEAD"),
        "git_status": git_output("status", "--short"),
        "script_sha256": sha256(Path(__file__).resolve()),
        "publication_manifest_sha256": sha256(MANIFEST_PATH),
        "publication_config_sha256": sha256(CONFIG_PATH),
        "input_sha256": source_hashes,
        "output_sha256": outputs,
    }

    (OUTPUT / "table_provenance.json").write_text(
        json.dumps(provenance, indent=4),
        encoding="utf-8",
    )

    print("\nPRIMARY RESULTS")
    print(primary.to_string(index=False))

    print("\nRECOVERY EFFECTS")
    print(
        recovery[
            [
                "experiment",
                "control",
                "candidate",
                "paired_seeds",
                "mean_delta_tir_pct",
                "mean_delta_tbr_70_pct",
                "mean_delta_tar_180_pct",
            ]
        ].to_string(index=False)
    )

    print("\nEVIDENCE TABLE GENERATION COMPLETE")


if __name__ == "__main__":
    main()

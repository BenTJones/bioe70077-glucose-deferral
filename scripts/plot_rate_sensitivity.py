"""Visualise descriptive realised-rate sensitivity comparisons."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from scripts.publication_utils import (
    check,
    configure_style,
    export_figure,
    load_publication,
    read_source_csv,
)


def main():
    config, manifest = load_publication()
    configure_style(config)

    frame, path = read_source_csv(
        config,
        manifest,
        "rate_matching",
        "all_matches.csv",
    )

    required = {
        "cohort",
        "ensemble_id",
        "contrast",
        "candidate_id",
        "primary",
        "status",
        "disagreement_rate_pct",
        "diff_tbr_70_pct",
    }

    check(
        required.issubset(frame.columns),
        "Unexpected rate-matching schema",
    )

    check(
        frame["status"].isin(
            ["matched", "outside_common_support"]
        ).all(),
        "Unknown match status",
    )

    check(
        frame["primary"].dtype == bool,
        "Expected boolean primary flags",
    )

    check(
        not frame.duplicated([
            "cohort",
            "ensemble_id",
            "contrast",
            "candidate_id",
        ]).any(),
        "Duplicate match",
    )

    check(
        frame.loc[
            frame["status"].eq("matched"),
            "diff_tbr_70_pct",
        ].between(-100, 100).all(),
        "Invalid matched TBR",
    )

    colours = config["figure_style"]["colours"]
    cohorts = config["design"]["cohort_order"]
    ids = config["design"]["ensemble_ids"]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(7.0, 4.6),
        layout="constrained",
        sharey=True,
    )

    ensemble_colours = [
        colours["blue"],
        colours["orange"],
        colours["green"],
        colours["purple"],
        colours["sky"],
    ]

    for row, contrast in enumerate(("C-F", "C-G")):
        for col, cohort in enumerate(cohorts):
            ax = axes[row, col]

            subset = frame[
                (frame["cohort"] == cohort)
                & (frame["contrast"] == contrast)
            ]

            check(
                not subset.empty,
                f"Missing group: {cohort}/{contrast}",
            )

            matched = subset.loc[
                subset["status"].eq("matched")
            ]

            primary_rows = subset.loc[
                subset["primary"]
            ]

            check(
                len(primary_rows) == len(ids)
                and set(primary_rows["ensemble_id"]) == set(ids),
                f"Invalid primary rows: {cohort}/{contrast}",
            )

            count = int(
                primary_rows["status"].eq("matched").sum()
            )

            for ensemble, colour in zip(
                ids,
                ensemble_colours,
            ):
                group = matched[
                    matched["ensemble_id"] == ensemble
                ].sort_values("disagreement_rate_pct")

                ax.scatter(
                    group["disagreement_rate_pct"],
                    group["diff_tbr_70_pct"],
                    color=colour,
                    s=14,
                    label=ensemble,
                )

                primary = group.loc[group["primary"]]

                ax.scatter(
                    primary["disagreement_rate_pct"],
                    primary["diff_tbr_70_pct"],
                    facecolors="none",
                    edgecolors=colour,
                    s=48,
                    linewidth=0.9,
                )

            ax.axhline(
                0,
                color=colours["grey"],
                linestyle="--",
                linewidth=0.9,
            )

            ax.set_title(
                f"{cohort.capitalize()}  {contrast}\n"
                f"All {len(matched)}/{len(subset)}"
                f"   Primary {count}/{len(ids)}",
                fontsize=8,
                loc="left",
            )

            ax.set_xlabel("Realised deferral (%)")

            if col == 0:
                ax.set_ylabel(
                    "Matched TBR70 difference (pp)"
                )

            ax.grid(True)

            print(
                cohort,
                contrast,
                f"matched={len(matched)}/{len(subset)}",
                f"primary={count}/{len(ids)}",
            )

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=5,
        fontsize=7,
        title="Circles mark matched primary points",
        title_fontsize=7,
    )

    export_figure(
        fig,
        "fig08_rate_sensitivity",
        config,
        [path],
        Path(__file__).resolve(),
    )

    print("\nRATE SENSITIVITY COMPLETE")


if __name__ == "__main__":
    main()
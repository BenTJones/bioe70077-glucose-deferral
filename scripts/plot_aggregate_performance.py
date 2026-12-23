"""Summarise aggregate performance and paired ensemble outcomes."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.publication_utils import (
    check,
    configure_style,
    export_figure,
    load_publication,
    read_source_csv,
)


CONTROLLERS = ("A", "B", "C", "D", "F", "G")

LABELS = {
    "A": "Single PPO",
    "B": "Ensemble",
    "C": "Disagreement",
    "D": "Reference (single)",
    "F": "Random deferral",
    "G": "Observable risk",
}


def validate(frame, config):
    keys = ["cohort", "ensemble_id", "controller"]

    check(
        not frame.duplicated(keys).any(),
        "Duplicate ensemble outcomes",
    )

    check(
        frame[["tir_pct", "tbr_70_pct"]]
        .apply(lambda x: x.between(0, 100))
        .all()
        .all(),
        "Invalid glucose outcome",
    )

    expected = set(config["design"]["ensemble_ids"])

    for cohort in config["design"]["cohort_order"]:
        for controller in CONTROLLERS:
            group = frame[
                (frame["cohort"] == cohort)
                & (frame["controller"] == controller)
            ]

            expected_ids = (
                {"reference"}
                if controller == "D"
                else expected
            )

            check(
                set(group["ensemble_id"]) == expected_ids,
                f"Incomplete group: {cohort}/{controller}",
            )

def controller_colours(config):
    c = config["figure_style"]["colours"]

    return dict(zip(
        CONTROLLERS,
        [
            c["grey"],
            c["sky"],
            c["blue"],
            c["green"],
            c["orange"],
            c["purple"],
        ],
    ))


def plot_aggregate(ax, frame, cohorts, colours):
    positions = np.arange(len(cohorts))
    width = 0.12

    for i, controller in enumerate(CONTROLLERS):
        subset = frame[
            frame["controller"] == controller
        ]

        grouped = subset.groupby("cohort")["tbr_70_pct"]

        mean = grouped.mean().reindex(cohorts)
        sd = grouped.std(ddof=1).reindex(cohorts)

        ax.errorbar(
            positions + (i - 2.5) * width,
            mean,
            yerr=None if controller == "D" else sd,
            fmt="o",
            color=colours[controller],
            markersize=4,
            capsize=2,
            linewidth=0.9,
            label=LABELS[controller],
        )

    ax.set_xticks(
        positions,
        [c.capitalize() for c in cohorts],
    )

    ax.set_ylabel("Observed TBR70 (%)")
    ax.set_title(
        "A  Aggregate hypoglycaemia",
        loc="left",
    )
    ax.grid(axis="y")


def plot_profile(ax, frame, cohort, colours):
    thresholds = np.linspace(0, 100, 1001)

    for controller in CONTROLLERS:
        values = frame.loc[
            (frame["cohort"] == cohort)
            & (frame["controller"] == controller),
            "tir_pct",
        ].to_numpy()

        if controller == "D":
            ax.axvline(
                values.item(),
                color=colours[controller],
                linestyle=":",
                linewidth=1.4,
            )
            continue

        survival = (
            values[:, None] >= thresholds[None, :]
        ).mean(axis=0)

        ax.step(
            thresholds,
            survival,
            where="pre",
            color=colours[controller],
            linewidth=1.1,
        )

    ax.set_xlim(0, 100)
    ax.set_ylim(-0.03, 1.03)

    ax.set_xlabel("Observed TIR threshold (%)")
    ax.set_ylabel("Fraction of ensembles")
    ax.grid(True)


def paired_improvement(frame, cohorts):
    rows = []

    for cohort in cohorts:
        subset = frame[
            (frame["cohort"] == cohort)
            & frame["controller"].isin(["B", "C", "F", "G"])
        ]

        pivot = subset.pivot(
            index="ensemble_id",
            columns="controller",
            values="tbr_70_pct",
        )

        for comparator in ("B", "F", "G"):
            delta = pivot["C"] - pivot[comparator]

            check(
                delta.notna().all(),
                f"Missing paired outcome: {cohort}/C-{comparator}",
            )

            check(
                len(delta) == 5,
                f"Unexpected paired sample size: {cohort}/C-{comparator}",
            )

            wins = int((delta < 0).sum())
            ties = int((delta == 0).sum())
            losses = int((delta > 0).sum())

            rows.append({
                "cohort": cohort,
                "contrast": f"C-{comparator}",
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "n": len(delta),
                "win_fraction": wins / len(delta),
                "mean_difference_pp": delta.mean(),
            })

    return pd.DataFrame(rows)


def plot_improvement(ax, summary, cohorts, config):
    colours = config["figure_style"]["colours"]

    offsets = [-0.22, 0.0, 0.22]

    for offset, contrast, colour in zip(
        offsets,
        ("C-B", "C-F", "C-G"),
        (
            colours["sky"],
            colours["blue"],
            colours["purple"],
        ),
    ):
        subset = (
            summary[summary["contrast"] == contrast]
            .set_index("cohort")
            .reindex(cohorts)
        )

        y = np.arange(len(cohorts)) + offset

        ax.scatter(
            subset["win_fraction"],
            y,
            color=colour,
            s=24,
            label=contrast,
        )

        for position, (_, row) in zip(
            y, subset.iterrows()
        ):
            ax.annotate(
                f"{int(row['wins'])}/{int(row['n'])}",
                (row["win_fraction"], position),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=7,
            )

    ax.axvline(
        0.5,
        color=colours["grey"],
        linestyle="--",
        linewidth=0.9,
    )

    ax.set_xlim(-0.05, 1.15)

    ax.set_yticks(
        np.arange(len(cohorts)),
        [c.capitalize() for c in cohorts],
    )

    ax.invert_yaxis()
    ax.set_xlabel("Paired ensemble win fraction")
    ax.set_title("E  Observed improvement", loc="left")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.27),
        ncol=3,
        fontsize=6,
        columnspacing=0.4,
        handletextpad=0.1,
    )
    ax.grid(axis="x")


def main():
    config, manifest = load_publication()
    configure_style(config)

    frame, source = read_source_csv(
        config,
        manifest,
        "primary",
        "ensemble_summary.csv",
    )

    validate(frame, config)

    cohorts = config["design"]["cohort_order"]
    colours = controller_colours(config)

    summary = paired_improvement(frame, cohorts)

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(7.0, 5.0),
        layout="constrained",
    )

    plot_aggregate(
        axes[0, 0],
        frame,
        cohorts,
        colours,
    )

    for ax, cohort, letter in zip(
        (axes[0, 1], axes[0, 2], axes[1, 0]),
        cohorts,
        ("B", "C", "D"),
    ):
        plot_profile(ax, frame, cohort, colours)

        ax.set_title(
            f"{letter}  {cohort.capitalize()} profile",
            loc="left",
        )

    plot_improvement(
        axes[1, 1],
        summary,
        cohorts,
        config,
    )

    handles, labels = axes[0, 0].get_legend_handles_labels()

    axes[1, 2].axis("off")
    axes[1, 2].legend(
        handles,
        labels,
        loc="center",
    )

    export_figure(
        fig,
        "fig07_aggregate_performance",
        config,
        [source],
        Path(__file__).resolve(),
    )

    print("\nPAIRED IMPROVEMENT")
    print(summary.to_string(index=False))

    print("\nAGGREGATE PERFORMANCE")

    print(
        frame.groupby(["cohort", "controller"])[
            [
                "tir_pct",
                "tbr_70_pct",
                "completion_pct",
                "termination_pct",
            ]
        ]
        .agg(["mean", "std"])
        .to_string()
    )


if __name__ == "__main__":
    main()

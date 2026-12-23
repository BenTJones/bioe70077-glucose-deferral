"""Plot the frozen primary disagreement versus random comparison."""

from pathlib import Path

import numpy as np

from scripts.publication_utils import (
    check,
    load_publication,
    read_source_csv,
    configure_style,
    export_figure,
)

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


FIGURE_NAME = "fig02_primary_results"

ATOL = 1e-8


def close(actual, expected, label):

    try:

        np.testing.assert_allclose(
            actual,
            expected,
            atol=ATOL,
            rtol=0,
            equal_nan=False,
        )

    except AssertionError as error:

        raise RuntimeError(
            f"Numerical disagreement: {label}\n{error}"
        ) from error


def load_data(config, manifest):

    ensemble, ensemble_path = read_source_csv(
        config,
        manifest,
        "primary",
        "ensemble_summary.csv",
    )

    contrasts, contrast_path = read_source_csv(
        config,
        manifest,
        "primary",
        "paired_contrasts.csv",
    )

    design = config["design"]

    ensemble = ensemble[
        ensemble["controller"].isin(["C", "F"])
    ].copy()

    contrasts = contrasts[
        contrasts["contrast"]
        == design["primary_contrast"]
    ].copy()

    check(
        not ensemble.duplicated(
            [
                "cohort",
                "ensemble_id",
                "controller",
            ]
        ).any(),
        "Duplicate ensemble-level observations",
    )

    check(
        not contrasts["cohort"].duplicated().any(),
        "Duplicate primary population contrasts",
    )

    check(
        set(contrasts["cohort"])
        == set(design["cohort_order"]),
        "Incorrect contrast cohort set",
    )

    check(
        set(ensemble["cohort"])
        == set(design["cohort_order"]),
        "Incorrect ensemble cohort set",
    )

    metrics = [
        "tbr_70_pct",
        "deferral_rate_pct",
        "completion_pct",
        "termination_pct",
    ]

    for metric in metrics:

        check(
            np.isfinite(
                ensemble[metric]
            ).all(),
            f"Missing values: {metric}",
        )

        check(
            ensemble[metric].between(
                0.0,
                100.0,
            ).all(),
            f"Invalid percentage: {metric}",
        )

    return (
        ensemble,
        contrasts.set_index("cohort"),
        [ensemble_path, contrast_path],
    )


def paired_values(
    ensemble,
    cohort,
    metric,
    ensemble_ids,
):

    selected = ensemble[
        ensemble["cohort"] == cohort
    ]

    pivot = selected.pivot(
        index="ensemble_id",
        columns="controller",
        values=metric,
    )

    check(
        set(pivot.index) == set(ensemble_ids),
        f"Unexpected ensemble IDs: {cohort}",
    )

    check(
        set(pivot.columns) == {"C", "F"},
        f"Unexpected controllers: {cohort}",
    )

    pivot = pivot.loc[ensemble_ids]

    check(
        not pivot.isna().any().any(),
        f"Incomplete pairing: {cohort}, {metric}",
    )

    disagreement = pivot["C"].to_numpy(
        dtype=float
    )

    random = pivot["F"].to_numpy(
        dtype=float
    )

    return disagreement, random


def prepare_results(
    ensemble,
    contrasts,
    config,
):

    design = config["design"]

    cohorts = design["cohort_order"]
    ensemble_ids = design["ensemble_ids"]
    tolerance = design["rate_tolerance_pp"]

    results = {}

    for cohort in cohorts:

        row = contrasts.loc[cohort]

        tbr_c, tbr_f = paired_values(
            ensemble,
            cohort,
            "tbr_70_pct",
            ensemble_ids,
        )

        rate_c, rate_f = paired_values(
            ensemble,
            cohort,
            "deferral_rate_pct",
            ensemble_ids,
        )

        completion_c, completion_f = paired_values(
            ensemble,
            cohort,
            "completion_pct",
            ensemble_ids,
        )

        termination_c, termination_f = paired_values(
            ensemble,
            cohort,
            "termination_pct",
            ensemble_ids,
        )

        tbr_difference = tbr_c - tbr_f
        rate_difference = rate_c - rate_f

        complete_difference = (
            completion_c - completion_f
        )

        termination_difference = (
            termination_c - termination_f
        )

        matched = int(
            (
                np.abs(rate_difference)
                <= tolerance
            ).sum()
        )

        close(
            tbr_difference.mean(),
            row["tbr_70_pct_diff"],
            f"{cohort} TBR contrast",
        )

        close(
            rate_difference.mean(),
            row["deferral_rate_pct_diff"],
            f"{cohort} rate contrast",
        )

        close(
            complete_difference.mean(),
            row["completion_pct_diff"],
            f"{cohort} completion contrast",
        )

        close(
            termination_difference.mean(),
            row["termination_pct_diff"],
            f"{cohort} termination contrast",
        )

        check(
            matched
            == row["ensembles_within_rate_tolerance"],
            f"Rate tolerance mismatch: {cohort}",
        )

        low = float(row["ci_lower"])
        high = float(row["ci_upper"])

        if cohort == "adult":

            check(
                np.isnan(low) and np.isnan(high),
                "Unexpected adult bootstrap interval",
            )

        else:

            check(
                np.isfinite(low)
                and np.isfinite(high)
                and low <= high,
                f"Invalid bootstrap interval: {cohort}",
            )

        results[cohort] = {
            "tbr_difference": tbr_difference,
            "rate_difference": rate_difference,
            "completion_c": completion_c,
            "completion_f": completion_f,
            "termination_c": termination_c,
            "termination_f": termination_f,
            "ci_lower": low,
            "ci_upper": high,
            "matched": matched,
        }

    return results


def print_results(results):

    print("\nPRIMARY FIGURE STATISTICS")

    for cohort, result in results.items():

        tbr = result["tbr_difference"]
        rate = result["rate_difference"]

        print(f"\n{cohort.upper()}")

        print(
            "  TBR difference (pp):",
            f"{tbr.mean():+.6f}",
        )

        print(
            "  Between-ensemble SD (pp):",
            f"{tbr.std(ddof=1):.6f}",
        )

        print(
            "  Deferral difference (pp):",
            f"{rate.mean():+.6f}",
        )

        print(
            "  Within tolerance:",
            f"{result['matched']}/{len(rate)}",
        )

        print(
            "  Completion C/F (%):",
            f"{result['completion_c'].mean():.6f}",
            "/",
            f"{result['completion_f'].mean():.6f}",
        )

        print(
            "  Termination C/F (%):",
            f"{result['termination_c'].mean():.6f}",
            "/",
            f"{result['termination_f'].mean():.6f}",
        )

        if np.isfinite(result["ci_lower"]):

            print(
                "  95% bootstrap interval:",
                f"[{result['ci_lower']:.6f}, "
                f"{result['ci_upper']:.6f}]",
            )


def draw_difference_panel(
    axis,
    results,
    config,
    metric,
    intervals=False,
    tolerance_band=False,
):

    colours = config["figure_style"]["colours"]

    cohorts = config["design"]["cohort_order"]

    tolerance = config["design"][
        "rate_tolerance_pp"
    ]

    if tolerance_band:

        axis.axvspan(
            -tolerance,
            tolerance,
            color=colours["tolerance"],
            zorder=0,
        )

    axis.axvline(
        0.0,
        color=colours["black"],
        linewidth=0.8,
        linestyle="--",
        zorder=1,
    )

    for index, cohort in enumerate(cohorts):

        result = results[cohort]

        values = result[metric]

        offsets = np.linspace(
            -0.27,
            0.13,
            len(values),
        )

        axis.scatter(
            values,
            index + offsets,
            s=15,
            marker="o",
            color=colours["blue"],
            edgecolor="white",
            linewidth=0.35,
            zorder=3,
        )

        mean_y = index + 0.28

        if intervals and np.isfinite(
            result["ci_lower"]
        ):

            low = result["ci_lower"]
            high = result["ci_upper"]

            axis.hlines(
                mean_y,
                low,
                high,
                color=colours["orange"],
                linewidth=1.4,
                zorder=4,
            )

            axis.vlines(
                [low, high],
                mean_y - 0.045,
                mean_y + 0.045,
                color=colours["orange"],
                linewidth=0.9,
                zorder=4,
            )

        axis.scatter(
            values.mean(),
            mean_y,
            marker="D",
            s=27,
            color=colours["orange"],
            edgecolor="white",
            linewidth=0.45,
            zorder=5,
        )

    axis.xaxis.set_major_locator(
        MaxNLocator(nbins=5)
    )

    axis.grid(
        axis="x",
        linestyle="-",
    )

    axis.margins(x=0.10)


def draw_completion_panel(
    axis,
    results,
    config,
):

    colours = config["figure_style"]["colours"]

    cohorts = config["design"]["cohort_order"]

    for index, cohort in enumerate(cohorts):

        result = results[cohort]

        disagreement = result["completion_c"]
        random = result["completion_f"]

        offsets = np.linspace(
            -0.27,
            0.13,
            len(disagreement),
        )

        for offset, value_c, value_f in zip(
            offsets,
            disagreement,
            random,
        ):

            y = index + offset

            axis.plot(
                [value_c, value_f],
                [y, y],
                color=colours["grey"],
                linewidth=0.75,
                zorder=1,
            )

        axis.scatter(
            disagreement,
            index + offsets,
            marker="o",
            s=16,
            color=colours["blue"],
            edgecolor="white",
            linewidth=0.35,
            zorder=3,
        )

        axis.scatter(
            random,
            index + offsets,
            marker="^",
            s=18,
            facecolor="none",
            edgecolor=colours["orange"],
            linewidth=0.8,
            zorder=4,
        )

        mean_y = index + 0.28

        axis.plot(
            [
                disagreement.mean(),
                random.mean(),
            ],
            [mean_y, mean_y],
            color=colours["black"],
            linewidth=1.0,
            zorder=2,
        )

        axis.scatter(
            disagreement.mean(),
            mean_y,
            marker="o",
            s=28,
            color=colours["blue"],
            edgecolor=colours["black"],
            linewidth=0.5,
            zorder=4,
        )

        axis.scatter(
            random.mean(),
            mean_y,
            marker="^",
            s=30,
            facecolor="white",
            edgecolor=colours["orange"],
            linewidth=1.0,
            zorder=5,
        )

    axis.set_xlim(-3, 105)

    axis.set_xticks(
        [0, 25, 50, 75, 100]
    )

    axis.grid(
        axis="x",
        linestyle="-",
    )


def build_figure(results, config):

    style = config["figure_style"]
    colours = style["colours"]

    cohorts = config["design"]["cohort_order"]

    figure, axes = plt.subplots(
        1,
        3,
        figsize=(
            style["double_column_width_inches"],
            3.25,
        ),
        sharey=True,
    )

    figure.subplots_adjust(
        left=0.125,
        right=0.975,
        bottom=0.295,
        top=0.865,
        wspace=0.22,
    )

    draw_difference_panel(
        axes[0],
        results,
        config,
        metric="tbr_difference",
        intervals=True,
    )

    draw_difference_panel(
        axes[1],
        results,
        config,
        metric="rate_difference",
        tolerance_band=True,
    )

    draw_completion_panel(
        axes[2],
        results,
        config,
    )

    titles = [
        "A   Hypoglycaemia",
        "B   Deferral rate",
        "C   Completion",
    ]

    labels = [
    	"TBR70: C − F (pp)",
    	"Deferral: C − F (pp)",
    	"Episode completion (%)",
	]

    for axis, title, label in zip(
        axes,
        titles,
        labels,
    ):

        axis.set_title(
            title,
            loc="left",
        )

        axis.set_xlabel(
            label,
            labelpad=5,
        )

        axis.set_ylim(
            len(cohorts) - 0.48,
            -0.48,
        )

        axis.tick_params(
            axis="y",
            length=0,
        )

        for boundary in [0.5, 1.5]:

            axis.axhline(
                boundary,
                color=colours["light_grey"],
                linewidth=0.55,
                zorder=0,
            )

    axes[0].set_yticks(
        range(len(cohorts))
    )

    axes[0].set_yticklabels(
        [
            "Adult",
            "Adolescent",
            "Child",
        ]
    )

    difference_handles = [
        Line2D(
            [],
            [],
            marker="o",
            color=colours["blue"],
            linestyle="none",
            markersize=4,
            label="Ensemble difference",
        ),
        Line2D(
            [],
            [],
            marker="D",
            color=colours["orange"],
            linestyle="none",
            markersize=4.5,
            label="Mean difference",
        ),
        Line2D(
            [],
            [],
            color=colours["orange"],
            linewidth=1.4,
            label="95% bootstrap interval (A)",
        ),
        Patch(
            facecolor=colours["tolerance"],
            edgecolor="none",
            label="±2 pp tolerance (B)",
        ),
    ]

    completion_handles = [
        Line2D(
            [],
            [],
            marker="o",
            color=colours["blue"],
            linestyle="none",
            markersize=4,
            label="Disagreement (C)",
        ),
        Line2D(
            [],
            [],
            marker="^",
            markerfacecolor="none",
            markeredgecolor=colours["orange"],
            linestyle="none",
            markersize=5,
            label="Random (F)",
        ),
    ]

    figure.legend(
        handles=difference_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.095),
        ncol=4,
        columnspacing=1.3,
        handletextpad=0.5,
        handlelength=1.5,
    )

    figure.legend(
        handles=completion_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=2,
        columnspacing=1.8,
        handletextpad=0.5,
    )

    return figure


def main():

    print("PRIMARY RESULTS FIGURE\n")

    config, manifest = load_publication()

    configure_style(config)

    ensemble, contrasts, inputs = load_data(
        config,
        manifest,
    )

    results = prepare_results(
        ensemble,
        contrasts,
        config,
    )

    print_results(results)

    figure = build_figure(
        results,
        config,
    )

    print("\nFIGURE EXPORT")

    export_figure(
        figure=figure,
        name=FIGURE_NAME,
        config=config,
        inputs=inputs,
        script_path=Path(__file__).resolve(),
    )

    print("\nPRIMARY FIGURE GENERATION COMPLETE")


if __name__ == "__main__":
    main()
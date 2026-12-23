"""Generate disagreement and exploratory recovery publication figures."""

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.publication_utils import (
    check,
    load_publication,
    read_source_csv,
    configure_style,
    export_figure,
)

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator


SCRIPT_PATH = Path(__file__).resolve()

CONDITION_ORDER = [
    "R0",
    "R1",
    "MLP",
    "LSTM",
    "lambda_097",
    "F1",
    "F2",
    "F3",
    "relative",
    "long",
]

CONDITION_LABELS = {
    "R0": "B: MLP",
    "R1": "B: LSTM",
    "MLP": "D: MLP",
    "LSTM": "D: LSTM",
    "lambda_097": "E: GAE 0.97",
    "F1": "F1",
    "F2": "F2",
    "F3": "F3",
    "relative": "G: Relative",
    "long": "H: Long",
}

EXPERIMENT_STYLES = {
    "EXP-7B": ("blue", "o"),
    "EXP-7D": ("orange", "s"),
    "EXP-7E": ("green", "^"),
    "EXP-7F": ("purple", "D"),
    "EXP-7G": ("yellow", "v"),
    "EXP-7H": ("sky", "P"),
}

PATIENCE = ["adult#004", "adult#005"]

ATOL = 1e-8


def close(actual, expected, label):

    try:
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=0,
            atol=ATOL,
        )

    except AssertionError as error:
        raise RuntimeError(
            f"Numerical mismatch: {label}\n{error}"
        ) from error


def marker_handle(colour, marker, label):

    return Line2D(
        [],
        [],
        color=colour,
        marker=marker,
        linestyle="none",
        markersize=4.5,
        label=label,
    )


def experiment_handles(config):

    colours = config["figure_style"]["colours"]

    return [
        marker_handle(
            colours[colour],
            marker,
            experiment,
        )
        for experiment, (colour, marker)
        in EXPERIMENT_STYLES.items()
    ]


def label_panel(axis, title):

    axis.set_title(
        title,
        loc="left",
    )


def validate_ap_data(frame, config):

    expected = pd.MultiIndex.from_product(
        [
            config["design"]["ensemble_ids"],
            config["design"]["cohort_order"],
            ["all_states", "incident"],
        ],
        names=[
            "ensemble_id",
            "cohort",
            "analysis",
        ],
    )

    actual = pd.MultiIndex.from_frame(
        frame[
            [
                "ensemble_id",
                "cohort",
                "analysis",
            ]
        ]
    )

    check(
        actual.is_unique,
        "Duplicate disagreement-analysis records",
    )

    check(
        actual.difference(expected).empty
        and expected.difference(actual).empty,
        "Incomplete disagreement-analysis grid",
    )

    for column in [
        "event_prevalence",
        "ap_disagreement",
        "ap_observable_risk",
    ]:

        check(
            np.isfinite(frame[column]).all()
            and frame[column].between(0, 1).all(),
            f"Invalid AP metric: {column}",
        )

    close(
        frame["event_prevalence"],
        frame["positive_windows"]
        / frame["complete_windows"],
        "Event prevalence",
    )

    close(
        frame["ap_difference"],
        frame["ap_disagreement"]
        - frame["ap_observable_risk"],
        "Paired AP difference",
    )

    close(
        frame["positive_windows"]
        + frame["negative_windows"],
        frame["complete_windows"],
        "Complete window accounting",
    )

    close(
        frame["complete_windows"]
        + frame["excluded_incomplete_windows"],
        frame["eligible_states"],
        "Eligible window accounting",
    )

    check(
        frame["both_classes_present"].eq(True).all(),
        "AP comparison includes a single-class group",
    )


def plot_ap_panel(axis, frame, analysis, config):

    colours = config["figure_style"]["colours"]

    cohorts = config["design"]["cohort_order"]
    ensemble_ids = config["design"]["ensemble_ids"]

    for i, cohort in enumerate(cohorts):

        selected = frame[
            (frame["cohort"] == cohort)
            & (frame["analysis"] == analysis)
        ].set_index("ensemble_id").loc[ensemble_ids]

        offsets = np.linspace(
            -0.28,
            0.28,
            len(selected),
        )

        for offset, (_, row) in zip(
            offsets,
            selected.iterrows(),
        ):

            y = i + offset

            axis.plot(
                [
                    row["ap_disagreement"],
                    row["ap_observable_risk"],
                ],
                [y, y],
                color=colours["grey"],
                linewidth=0.8,
                zorder=1,
            )

            axis.scatter(
                row["event_prevalence"],
                y,
                marker="|",
                color=colours["black"],
                s=28,
                linewidth=1.1,
                zorder=2,
            )

            axis.scatter(
                row["ap_disagreement"],
                y,
                marker="o",
                s=18,
                color=colours["blue"],
                edgecolor="white",
                linewidth=0.4,
                zorder=3,
            )

            axis.scatter(
                row["ap_observable_risk"],
                y,
                marker="^",
                s=22,
                color=colours["orange"],
                edgecolor="white",
                linewidth=0.4,
                zorder=4,
            )

    axis.set_xlim(-0.02, 1.02)

    axis.set_xticks(
        np.linspace(0, 1, 6)
    )

    axis.set_ylim(
        len(cohorts) - 0.48,
        -0.48,
    )

    axis.set_xlabel("Average precision")

    axis.grid(axis="x")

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


def figure_disagreement(config, manifest):

    frame, source = read_source_csv(
        config,
        manifest,
        "disagreement",
        "ensemble_summary.csv",
    )

    validate_ap_data(frame, config)

    style = config["figure_style"]
    colours = style["colours"]

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(
            style["double_column_width_inches"],
            3.0,
        ),
        sharey=True,
    )

    figure.subplots_adjust(
        left=0.13,
        right=0.97,
        bottom=0.23,
        top=0.86,
        wspace=0.18,
    )

    plot_ap_panel(
        axes[0],
        frame,
        "all_states",
        config,
    )

    plot_ap_panel(
        axes[1],
        frame,
        "incident",
        config,
    )

    label_panel(
        axes[0],
        "A   All eligible states",
    )

    label_panel(
        axes[1],
        "B   Incident events",
    )

    axes[0].set_yticks([0, 1, 2])

    axes[0].set_yticklabels(
        ["Adult", "Adolescent", "Child"]
    )

    figure.legend(
        handles=[
            marker_handle(
                colours["blue"],
                "o",
                "Disagreement",
            ),
            marker_handle(
                colours["orange"],
                "^",
                "Negative CGM",
            ),
            marker_handle(
                colours["black"],
                "|",
                "Event prevalence",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.045),
        ncol=3,
        columnspacing=2.0,
    )

    print("\nDISAGREEMENT STATISTICS")

    for (analysis, cohort), group in frame.groupby(
        ["analysis", "cohort"]
    ):

        print(
            analysis,
            cohort,
            "Disagreement AP:",
            f"{group['ap_disagreement'].mean():.6f}",
            "Observable AP:",
            f"{group['ap_observable_risk'].mean():.6f}",
            "Prevalence:",
            f"{group['event_prevalence'].mean():.6f}",
        )

    print("\nObservable-risk wins by analysis")

    print(
        frame.assign(
            observable_win=(
                frame["ap_observable_risk"]
                > frame["ap_disagreement"]
            )
        )
        .groupby("analysis")["observable_win"]
        .agg(["sum", "count"])
        .to_string()
    )

    print("\nPrediction-window accounting")

    print(
        frame.groupby("analysis")[
            [
                "eligible_states",
                "complete_windows",
                "excluded_incomplete_windows",
            ]
        ]
        .sum()
        .to_string()
    )

    export_figure(
        figure,
        "fig03_disagreement_informativeness",
        config,
        [source],
        SCRIPT_PATH,
    )


def load_recovery_data(config, manifest):

    policies, policy_path = read_source_csv(
        config,
        manifest,
        "recovery_summary",
        "recovery_policy_results.csv",
    )

    patients, patient_path = read_source_csv(
        config,
        manifest,
        "recovery_mechanisms",
        "patient_action_summary.csv",
    )

    expected = config["design"][
        "expected_recovery_policies"
    ]

    check(
        len(policies)
        == policies["policy_id"].nunique()
        == expected,
        "Invalid unique recovery policy count",
    )

    check(
        set(policies["condition"])
        == set(CONDITION_ORDER),
        "Unexpected recovery conditions",
    )

    check(
        not patients.duplicated(
            ["policy_id", "patient_name"]
        ).any(),
        "Duplicate patient-policy records",
    )

    check(
        set(patients["patient_name"])
        == set(PATIENCE),
        "Unexpected recovery patients",
    )

    grid = pd.MultiIndex.from_product(
        [
            policies["policy_id"],
            PATIENCE,
        ],
        names=[
            "policy_id",
            "patient_name",
        ],
    )

    observed = pd.MultiIndex.from_frame(
        patients[
            ["policy_id", "patient_name"]
        ]
    )

    check(
        grid.difference(observed).empty
        and observed.difference(grid).empty,
        "Incomplete recovery patient grid",
    )

    for name in ["tir_pct", "tbr_70_pct"]:

        check(
            policies[name].between(0, 100).all(),
            f"Invalid recovery outcome: {name}",
        )

    check(
        np.isfinite(
            patients[
                "ppo_reference_rate_ratio"
            ]
        ).all()
        and (
            patients["ppo_reference_rate_ratio"]
            >= 0
        ).all(),
        "Invalid PPO/reference ratios",
    )

    return policies, patients, [
        policy_path,
        patient_path,
    ]


def plot_competence(axis, policies, config):

    colours = config["figure_style"]["colours"]

    minimum_tir = config["competence"][
        "minimum_tir_pct"
    ]

    maximum_tbr = config["competence"][
        "maximum_tbr70_pct"
    ]

    rectangle = Rectangle(
        (minimum_tir, 0),
        100 - minimum_tir,
        maximum_tbr,
        facecolor=colours["tolerance"],
        edgecolor=colours["green"],
        linestyle="--",
        linewidth=0.8,
        zorder=0,
    )

    axis.add_patch(rectangle)

    for experiment, group in policies.groupby(
        "experiment"
    ):

        colour, marker = EXPERIMENT_STYLES[
            experiment
        ]

        axis.scatter(
            group["tir_pct"],
            group["tbr_70_pct"],
            color=colours[colour],
            marker=marker,
            s=31,
            edgecolor="white",
            linewidth=0.45,
            zorder=3,
        )

    incomplete = policies[
        policies["terminations"] > 0
    ]

    axis.scatter(
        incomplete["tir_pct"],
        incomplete["tbr_70_pct"],
        marker="o",
        facecolor="none",
        edgecolor=colours["black"],
        linewidth=0.9,
        s=80,
        zorder=4,
    )

    axis.set_xlim(20, 100)

    axis.set_ylim(
        -2.5,
        max(
            55,
            5 * np.ceil(
                policies["tbr_70_pct"].max()
                / 5
            ),
        ) + 2.5,
    )

    axis.set_xlabel("Observed TIR (%)")

    axis.set_ylabel("Observed TBR70 (%)")

    axis.xaxis.set_major_locator(
        MaxNLocator(nbins=5)
    )

    axis.grid(
        axis="both",
    )

    axis.text(
        85,
        maximum_tbr / 2,
        "Necessary\nthresholds",
        ha="center",
        va="center",
        fontsize=7,
        color=colours["green"],
    )


def plot_patient_ratios(axis, patients, config):

    colours = config["figure_style"]["colours"]

    axis.axvline(
        1.0,
        color=colours["black"],
        linestyle="--",
        linewidth=0.8,
    )

    for i, condition in enumerate(CONDITION_ORDER):

        group = patients[
            patients["condition"] == condition
        ]

        pivot = group.pivot(
            index="policy_id",
            columns="patient_name",
            values="ppo_reference_rate_ratio",
        )

        seeds = (
            group[
                ["policy_id", "training_seed"]
            ]
            .drop_duplicates()
            .sort_values("training_seed")
        )

        pivot = pivot.loc[
            seeds["policy_id"],
            PATIENCE,
        ]

        check(
            not pivot.isna().any().any(),
            f"Unpaired patients: {condition}",
        )

        if len(pivot) == 1:
            offsets = np.array([0.0])
        else:
            offsets = np.linspace(
                -0.30,
                0.30,
                len(pivot),
            )

        for offset, row in zip(
            offsets,
            pivot.to_numpy(),
        ):

            y = i + offset

            axis.plot(
                row,
                [y, y],
                color=colours["grey"],
                linewidth=0.7,
                zorder=1,
            )

        axis.scatter(
            pivot["adult#004"],
            i + offsets,
            marker="o",
            color=colours["orange"],
            s=17,
            edgecolor="white",
            linewidth=0.35,
            zorder=3,
        )

        axis.scatter(
            pivot["adult#005"],
            i + offsets,
            marker="s",
            color=colours["blue"],
            s=17,
            edgecolor="white",
            linewidth=0.35,
            zorder=3,
        )

    axis.set_yticks(
        range(len(CONDITION_ORDER))
    )

    axis.set_yticklabels(
        [
            CONDITION_LABELS[condition]
            for condition in CONDITION_ORDER
        ]
    )

    axis.set_ylim(
        len(CONDITION_ORDER) - 0.5,
        -0.5,
    )

    axis.set_xlim(
        0,
        max(
            3.25,
            patients[
                "ppo_reference_rate_ratio"
            ].max() * 1.08,
        ),
    )

    axis.set_xlabel(
        "Mean PPO/reference insulin-rate ratio"
    )

    axis.grid(axis="x")

    axis.tick_params(
        axis="y",
        length=0,
    )


def figure_recovery(config, manifest):

    policies, patients, inputs = (
        load_recovery_data(config, manifest)
    )

    style = config["figure_style"]
    colours = style["colours"]

    necessary = (
        (
            policies["tir_pct"]
            >= config["competence"]["minimum_tir_pct"]
        )
        & (
            policies["tbr_70_pct"]
            <= config["competence"]["maximum_tbr70_pct"]
        )
    )

    print("\nRECOVERY COMPETENCE STATISTICS")

    print(
        "Passing pooled thresholds:",
        int(necessary.sum()),
        "/",
        len(policies),
    )

    print(
        "Passing complete competence criteria:",
        int(
            policies[
                "passed_mapping_specific"
            ].sum()
        ),
    )

    print(
        "Policies with premature terminations:",
        int(
            (policies["terminations"] > 0).sum()
        ),
    )

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(
            style["double_column_width_inches"],
            3.8,
        ),
    )

    figure.subplots_adjust(
        left=0.11,
        right=0.975,
        bottom=0.25,
        top=0.90,
        wspace=0.54,
    )

    plot_competence(
        axes[0],
        policies,
        config,
    )

    plot_patient_ratios(
        axes[1],
        patients,
        config,
    )

    label_panel(
        axes[0],
        "A   Validation outcomes",
    )

    label_panel(
        axes[1],
        "B   Patient-specific delivery",
    )

    experiment_legend = experiment_handles(
        config
    )

    experiment_legend.append(
        Line2D(
            [],
            [],
            marker="o",
            markerfacecolor="none",
            markeredgecolor=colours["black"],
            linestyle="none",
            markersize=6,
            label="Terminated episode(s)",
        )
    )

    figure.legend(
        handles=experiment_legend,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.065),
        ncol=4,
        columnspacing=1.0,
        handletextpad=0.5,
    )

    figure.legend(
        handles=[
            marker_handle(
                colours["orange"],
                "o",
                "Adult 004",
            ),
            marker_handle(
                colours["blue"],
                "s",
                "Adult 005",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=2,
    )

    export_figure(
        figure,
        "fig04_recovery_outcomes",
        config,
        inputs,
        SCRIPT_PATH,
    )


def plot_training_panel(
    axis,
    progress,
    metric,
    config,
):

    colours = config["figure_style"]["colours"]

    seed_colours = {
        7201: colours["blue"],
        7202: colours["orange"],
        7203: colours["green"],
    }

    for seed, colour in seed_colours.items():

        for condition, linestyle in [
            ("F1", "--"),
            ("long", "-"),
        ]:

            group = progress[
                (progress["training_seed"] == seed)
                & (progress["condition"] == condition)
            ].sort_values("time/total_timesteps")

            expected_rows = (
                123 if condition == "F1"
                else 984
            )

            check(
                len(group) == expected_rows,
                f"Unexpected training records: "
                f"{seed}, {condition}",
            )

            budget = (
                251904 if condition == "F1"
                else 2015232
            )

            close(
                group["time/total_timesteps"],
                np.arange(
                    2048,
                    budget + 1,
                    2048,
                ),
                f"Training sequence: {seed}, {condition}",
            )

            axis.plot(
                group["time/total_timesteps"] / 1e6,
                group[metric],
                color=colour,
                linestyle=linestyle,
                linewidth=0.85,
                alpha=0.9,
            )

    axis.axvline(
        251904 / 1e6,
        color=colours["grey"],
        linewidth=0.8,
        linestyle=":",
    )

    axis.set_xlim(
        0,
        2.05,
    )

    axis.set_xticks(
        [0, 0.5, 1, 1.5, 2]
    )

    axis.set_xlabel(
        "Training transitions (millions)"
    )

    axis.grid(
        axis="y",
    )


def plot_responsiveness(
    axis,
    patients,
    config,
):

    colours = config["figure_style"]["colours"]

    selected = patients[
        patients["patient_name"] == "adult#004"
    ].copy()

    check(
        len(selected) == 30,
        "Unexpected adult004 policy count",
    )

    selected = selected.dropna(
        subset=[
            "cgm_action_correlation",
            "action_change_per_100_mgdl",
        ]
    )

    axis.axhline(
        0,
        linestyle="--",
        linewidth=0.8,
        color=colours["grey"],
    )

    axis.axvline(
        0,
        linestyle="--",
        linewidth=0.8,
        color=colours["grey"],
    )

    for experiment, group in selected.groupby(
        "experiment"
    ):

        colour, marker = EXPERIMENT_STYLES[
            experiment
        ]

        axis.scatter(
            group["cgm_action_correlation"],
            group["action_change_per_100_mgdl"],
            marker=marker,
            color=colours[colour],
            s=24,
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
        )

    axis.set_xlim(
        -1.08,
        1.08,
    )

    axis.set_xticks(
        [-1, -0.5, 0, 0.5, 1]
    )

    axis.set_xlabel(
        "Mean CGM–action correlation"
    )

    axis.set_ylabel(
        "Rate change per 100 mg/dL\n(U/min)"
    )

    axis.grid(axis="both")

    print(
        "Adult004 policies with valid "
        "response statistics:",
        len(selected),
        "/30",
    )


def figure_learning(config, manifest):

    progress, progress_path = read_source_csv(
        config,
        manifest,
        "recovery_mechanisms",
        "training_progress.csv",
    )

    patients, patient_path = read_source_csv(
        config,
        manifest,
        "recovery_mechanisms",
        "patient_action_summary.csv",
    )

    progress = progress[
        progress["condition"].isin(
            ["F1", "long"]
        )
    ].copy()

    check(
        len(progress) == 3 * (123 + 984),
        "Incorrect matched-budget training records",
    )

    style = config["figure_style"]
    colours = style["colours"]

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(
            style["double_column_width_inches"],
            5.0,
        ),
    )

    figure.subplots_adjust(
        left=0.14,
        right=0.97,
        bottom=0.12,
        top=0.93,
        wspace=0.40,
        hspace=0.68,
    )

    plot_training_panel(
        axes[0, 0],
        progress,
        "rollout/ep_rew_mean",
        config,
    )

    plot_training_panel(
        axes[0, 1],
        progress,
        "train/std",
        config,
    )

    plot_responsiveness(
        axes[1, 0],
        patients,
        config,
    )

    axes[0, 0].set_ylabel(
        "Rolling episode return"
    )

    axes[0, 1].set_ylabel(
        "Gaussian policy SD"
    )

    label_panel(
        axes[0, 0],
        "A   Training reward",
    )

    label_panel(
        axes[0, 1],
        "B   Stochastic exploration",
    )

    label_panel(
        axes[1, 0],
        "C   Adult 004 responsiveness",
    )

    legend_axis = axes[1, 1]

    legend_axis.axis("off")

    training_handles = [
        Line2D(
            [],
            [],
            color=colours["blue"],
            label="Seed 7201",
        ),
        Line2D(
            [],
            [],
            color=colours["orange"],
            label="Seed 7202",
        ),
        Line2D(
            [],
            [],
            color=colours["green"],
            label="Seed 7203",
        ),
        Line2D(
            [],
            [],
            color=colours["black"],
            linestyle="--",
            label="Short budget",
        ),
        Line2D(
            [],
            [],
            color=colours["black"],
            linestyle="-",
            label="Long budget",
        ),
    ]

    first_legend = legend_axis.legend(
        handles=training_handles,
        title="Panels A and B",
        loc="upper left",
        ncol=2,
        frameon=False,
    )

    legend_axis.add_artist(
        first_legend
    )

    legend_axis.legend(
        handles=experiment_handles(config),
        title="Panel C",
        loc="lower left",
        ncol=2,
        frameon=False,
    )

    print("\nMATCHED BUDGET LEARNING STATISTICS")

    rows = []

    for (condition, seed), group in progress.groupby(
        ["condition", "training_seed"]
    ):

        group = group.sort_values(
            "time/total_timesteps"
        )

        last = group.tail(20)

        rows.append(
            {
                "condition": condition,
                "seed": seed,
                "rollouts": len(group),
                "last20_reward": last[
                    "rollout/ep_rew_mean"
                ].mean(),
                "last20_gaussian_sd": last[
                    "train/std"
                ].mean(),
            }
        )

    print(
        pd.DataFrame(rows)
        .round(6)
        .to_string(index=False)
    )

    export_figure(
        figure,
        "fig05_learning_and_responsiveness",
        config,
        [
            progress_path,
            patient_path,
        ],
        SCRIPT_PATH,
    )


def main():

    config, manifest = load_publication()

    configure_style(config)

    figure_disagreement(
        config,
        manifest,
    )

    figure_recovery(
        config,
        manifest,
    )

    figure_learning(
        config,
        manifest,
    )

    print(
        "\nREMAINING MAIN FIGURES GENERATED"
    )


if __name__ == "__main__":
    main()
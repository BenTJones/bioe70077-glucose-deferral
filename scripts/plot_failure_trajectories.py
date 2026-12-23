"""Plot protocol-selected paired controller trajectories."""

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
        "failure_trajectories",
        "selected_trajectories.csv.gz",
    )

    colours = config["figure_style"]["colours"]

    controller_colours = {
        "C": colours["blue"],
        "F": colours["orange"],
    }

    cohorts = config["design"]["cohort_order"]

    for cohort in cohorts:
        subset = frame[frame["cohort"] == cohort]

        case_ids = sorted(subset["case_id"].unique())

        check(
            len(case_ids) == 3,
            f"Expected three selected cases: {cohort}",
        )

        fig, axes = plt.subplots(
            2,
            3,
            figsize=(7.0, 4.4),
            layout="constrained",
            sharex=True,
            sharey="row",
        )

        for col, case_id in enumerate(case_ids):
            case = subset[subset["case_id"] == case_id]

            check(
                set(case["controller"]) == {"C", "F"},
                f"Incomplete controller pair: {case_id}",
            )

            for key in (
                "patient_name",
                "episode_seed",
                "ensemble_id",
                "initial_bg",
            ):
                check(
                    case[key].nunique() == 1,
                    f"Pairing mismatch: {case_id}/{key}",
                )

            bg_ax = axes[0, col]
            insulin_ax = axes[1, col]

            bg_ax.axhspan(
                70,
                180,
                color=colours["tolerance"],
                alpha=0.55,
            )

            for controller in ("C", "F"):
                group = case[
                    case["controller"] == controller
                ].sort_values("decision")

                check(
                    not group["decision"].duplicated().any(),
                    f"Duplicate decision: {case_id}/{controller}",
                )

                colour = controller_colours[controller]

                bg_ax.plot(
                    group["elapsed_minutes"] / 60,
                    group["bg"],
                    color=colour,
                    linewidth=1.0,
                    label=controller,
                )

                insulin_ax.step(
                    group["decision_time_minutes"] / 60,
                    group["applied_insulin_rate"],
                    where="post",
                    color=colour,
                    linewidth=0.9,
                )

                if (
                    str(group["terminated"].iloc[-1]).lower()
                    == "true"
                ):
                    bg_ax.scatter(
                        group["elapsed_minutes"].iloc[-1] / 60,
                        group["bg"].iloc[-1],
                        color=colour,
                        marker="x",
                        s=22,
                        zorder=5,
                    )

            name = str(case["case"].iloc[0])

            if "minimum" in name:
                title = "Largest improvement"
            elif "maximum" in name:
                title = "Largest deterioration"
            elif "median" in name:
                title = "Median difference"
            else:
                title = name

            bg_ax.set_title(title)
            insulin_ax.set_xlabel("Time (hours)")

            bg_ax.grid(True)
            insulin_ax.grid(True)

            bg_ax.set_xlim(0, 24)

            print(
                cohort,
                case_id,
                case["patient_name"].iloc[0],
                case["episode_seed"].iloc[0],
            )

        axes[0, 0].set_ylabel("Simulated BG (mg/dL)")
        axes[1, 0].set_ylabel("Insulin rate (U/min)")
        axes[0, 0].legend(loc="best")

        export_figure(
            fig,
            f"figS01_trajectories_{cohort}",
            config,
            [path],
            Path(__file__).resolve(),
        )

    print("\nFAILURE TRAJECTORIES COMPLETE")


if __name__ == "__main__":
    main()

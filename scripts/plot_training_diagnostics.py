"""Plot benchmark learning and original PPO training diagnostics."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.publication_utils import (
    ROOT,
    check,
    configure_style,
    export_figure,
    load_publication,
    read_source_csv,
    relative,
    sha256,
)

from scripts.prepare_training_sources import OUTPUT


STEP_COLUMN = "time/total_timesteps"

SEEDS = (101, 201, 301)
BENCHMARK_REGISTRY = (
    ROOT
    / "results/processed/PUBLICATION/manifests"
    / "benchmark_curves.json"
)

EXPECTED_BENCHMARK_REGISTRY_SHA256 = (
    "d4975a53b20824fd1c5a658ef903c4c5b0f4cd7a17260051822278d49ee35dc6"
)

METRICS = {
    "rollout/ep_rew_mean": "Rolling episode return",
    "rollout/ep_len_mean": "Mean episode length (steps)",
    "train/explained_variance": "Explained variance",
    "train/value_loss": "Critic value loss",
    "train/approx_kl": "Approximate KL divergence",
    "train/std": "Gaussian policy SD",
}
def load_benchmark_registry(config, manifest):
    check(
        BENCHMARK_REGISTRY.is_file(),
        "Missing supplementary benchmark registry",
    )

    check(
        sha256(BENCHMARK_REGISTRY)
        == EXPECTED_BENCHMARK_REGISTRY_SHA256,
        "Supplementary benchmark registry has changed",
    )

    registry = json.loads(
        BENCHMARK_REGISTRY.read_text(
            encoding="utf-8"
        )
    )

    check(
        registry["experiment_id"]
        == config["experiment_id"],
        "Benchmark experiment ID mismatch",
    )

    files = registry["files"]

    check(
        len(files) == len(SEEDS)
        and {record["seed"] for record in files}
        == set(SEEDS),
        "Unexpected benchmark seed membership",
    )

    original = manifest["directories"]["benchmark"]

    existing = {
        record["path"]
        for record in original["files"]
    }

    check(
        not any(
            record["path"] in existing
            for record in files
        ),
        "Overlapping benchmark registrations",
    )

    augmented = {
        "directories": {
            "benchmark": {
                "files": original["files"] + files
            }
        }
    }

    print("Supplementary benchmark registry verified")

    return augmented

def load_original_training(config):
    check(
        OUTPUT.is_file(),
        "Run prepare_training_sources first",
    )

    manifest = json.loads(
        OUTPUT.read_text(encoding="utf-8")
    )

    expected = {
        f"{ensemble}_M{member:02d}"
        for ensemble in config["design"]["ensemble_ids"]
        for member in range(1, 6)
    }

    check(
        set(manifest["policies"]) == expected,
        "Unexpected registered ensemble membership",
    )

    frames = []
    paths = [OUTPUT]

    for policy, record in sorted(
        manifest["policies"].items()
    ):
        path = ROOT / record["path"]

        check(
            path.stat().st_size == record["bytes"],
            f"Size mismatch: {path}",
        )

        check(
            sha256(path) == record["sha256"],
            f"Hash mismatch: {path}",
        )

        frame = pd.read_csv(path)

        check(
            len(frame) == record["rows"],
            f"Row count mismatch: {path}",
        )

        check(
            frame[STEP_COLUMN].tolist()
            == [2048 * i for i in range(1, 124)],
            f"Unexpected timestep grid: {path}",
        )

        frame["policy_id"] = policy
        frame["ensemble_id"] = policy.split("_")[0]

        frames.append(frame)
        paths.append(path)

    return pd.concat(frames, ignore_index=True), paths


def panel_title(ax, letter, title):
    ax.set_title(
        f"{letter}  {title}",
        loc="left",
    )

    ax.grid(True)


def plot_policy_curves(ax, frame, metric, colours):
    for _, group in frame.groupby("policy_id"):
        group = group.sort_values(STEP_COLUMN)

        ax.plot(
            group[STEP_COLUMN] / 1000,
            group[metric],
            color=colours["blue"],
            alpha=0.18,
            linewidth=0.65,
        )

    pivot = frame.pivot(
        index=STEP_COLUMN,
        columns="policy_id",
        values=metric,
    )

    valid = pivot.notna().all(axis=1)
    pivot = pivot.loc[valid]

    check(
        not pivot.empty,
        f"No complete timestep grid for {metric}",
    )

    ax.plot(
        pivot.index / 1000,
        pivot.mean(axis=1),
        color=colours["black"],
        linewidth=1.6,
        label="Mean of 25 policies",
    )

    ax.set_xlabel("Logged transitions (thousands)")
    ax.set_ylabel(METRICS[metric])


def plot_learning_curves(config, manifest, training, paths):
    colours = config["figure_style"]["colours"]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(7.0, 2.8),
        layout="constrained",
    )

    inputs = list(paths)

    benchmark_manifest = load_benchmark_registry(
        config,
        manifest,
    )

    inputs.append(BENCHMARK_REGISTRY)

    seed_colours = [
        colours["blue"],
        colours["orange"],
        colours["green"],
    ]

    for seed, colour in zip(SEEDS, seed_colours):
        frame, path = read_source_csv(
            config,
            benchmark_manifest,
            "benchmark",
            f"analysis/training_seed_{seed}.csv",
        )

        check(
            frame["completed_episode_steps"].tolist()
            == list(range(200, 102401, 200)),
            f"Unexpected Pendulum training steps: {path}",
        )

        check(
            np.allclose(
                frame["rolling_return"],
                frame["r"].rolling(100).mean(),
                equal_nan=True,
            ),
            f"Rolling mean mismatch: {path}",
        )

        inputs.append(path)

        ax = axes[0]

        ax.plot(
            frame["completed_episode_steps"] / 1000,
            frame["rolling_return"],
            color=colour,
            linewidth=1.0,
            label=f"Seed {seed}",
        )

    panel_title(axes[0], "A", "Pendulum reproduction")

    axes[0].set_xlabel(
        "Completed episode steps (thousands)"
    )
    axes[0].set_ylabel("Rolling episode return")
    axes[0].legend(loc="lower right")

    plot_policy_curves(
        axes[1],
        training,
        "rollout/ep_rew_mean",
        colours,
    )

    panel_title(axes[1], "B", "Glucose PPO")
    axes[1].legend(loc="best")

    plot_policy_curves(
        axes[2],
        training,
        "rollout/ep_len_mean",
        colours,
    )

    horizon = config["design"]["expected_horizon"]

    axes[2].axhline(
        horizon,
        color=colours["grey"],
        linestyle="--",
        linewidth=0.9,
        label="Full horizon",
    )

    panel_title(axes[2], "C", "Episode completion")
    axes[2].legend(loc="best")

    export_figure(
        fig,
        "fig01_learning_curves",
        config,
        inputs,
        Path(__file__).resolve(),
    )


def plot_critic_diagnostics(config, training, paths):
    colours = config["figure_style"]["colours"]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.0, 5.0),
        layout="constrained",
    )

    panels = [
        ("A", "Critic explained variance",
         "train/explained_variance"),
        ("B", "Critic training loss",
         "train/value_loss"),
        ("C", "Policy update magnitude",
         "train/approx_kl"),
        ("D", "Stochastic exploration",
         "train/std"),
    ]

    for ax, (letter, title, metric) in zip(
        axes.flat, panels
    ):
        plot_policy_curves(
            ax,
            training,
            metric,
            colours,
        )

        panel_title(ax, letter, title)

    axes[0, 0].axhline(
        0,
        color=colours["grey"],
        linestyle="--",
        linewidth=0.9,
    )

    axes[0, 0].legend(loc="best")

    export_figure(
        fig,
        "fig06_critic_diagnostics",
        config,
        paths,
        Path(__file__).resolve(),
    )


def print_statistics(training):
    columns = list(METRICS)

    summaries = []

    for policy, group in training.groupby("policy_id"):
        group = group.sort_values(STEP_COLUMN)

        summary = (
            group[columns]
            .tail(20)
            .mean()
            .to_dict()
        )

        summary["policy_id"] = policy
        summaries.append(summary)

    final = pd.DataFrame(summaries)

    print("\nFINAL 20 LOGGED ITERATIONS")
    print(final.to_string(index=False))

    print("\nBETWEEN-POLICY SUMMARY")

    print(
        final[columns]
        .agg(["mean", "std", "min", "max"])
        .T
        .to_string()
    )



def main():
    config, manifest = load_publication()

    configure_style(config)

    training, paths = load_original_training(config)

    check(
        training["policy_id"].nunique() == 25,
        "Expected 25 original PPO policies",
    )

    print(f"Training records: {len(training)}")

    plot_learning_curves(
        config,
        manifest,
        training,
        paths,
    )

    plot_critic_diagnostics(
        config,
        training,
        paths,
    )

    print_statistics(training)

    print("\nTRAINING DIAGNOSTICS COMPLETE")


if __name__ == "__main__":
    main()

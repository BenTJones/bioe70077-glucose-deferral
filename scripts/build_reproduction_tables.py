"""Generate benchmark, experimental settings and compute tables."""

import json
import platform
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
    relative,
    sha256,
    verified_source,
)


OUTPUT = (
    ROOT / "results/processed/PUBLICATION/reproduction_tables"
)

MASTER = ROOT / "configs/exp_1_ensemble_training.json"

ENVIRONMENT = ROOT / "configs/exp_1_environment.json"

LOCK = ROOT / "requirements-lock.txt"

RESEARCH_LOG = ROOT / "research_log.md"

EXPECTED_TRAINING_SUMMARY_SHA256 = (
    "08e2c0b8a1eac64e9b9f53bf8dfec87b66e5a6c04c75b1209979120c214e9129"
)


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_table(frame, name, outputs):
    check(
        not frame.empty,
        f"Empty table: {name}",
    )

    csv_path = OUTPUT / f"{name}.csv"
    tex_path = OUTPUT / f"{name}.tex"

    frame.to_csv(
        csv_path,
        index=False,
        float_format="%.12g",
    )

    tex_path.write_text(
        frame.to_latex(
            index=False,
            escape=True,
            na_rep="--",
            float_format=lambda x: f"{x:.3f}",
        ),
        encoding="utf-8",
    )

    outputs[csv_path.name] = sha256(csv_path)
    outputs[tex_path.name] = sha256(tex_path)

    print(f"Saved: {relative(csv_path)}")
    print(f"Saved: {relative(tex_path)}")


def benchmark_results(config, manifest, benchmark, inputs):
    seeds = benchmark["training_seeds"]

    check(
        seeds == [101, 201, 301],
        "Unexpected benchmark training seeds",
    )

    episodes = benchmark["evaluation_episodes"]

    start = benchmark["evaluation_seed_start"]

    expected_seeds = list(
        range(start, start + episodes)
    )

    random, random_path = read_source_csv(
        config,
        manifest,
        "benchmark",
        "evaluation/random_baseline.csv",
    )

    inputs.append(random_path)

    initial_columns = [
        "initial_cos_theta",
        "initial_sin_theta",
        "initial_angular_velocity",
    ]

    check(
        len(random) == episodes == 750,
        "Unexpected random evaluation count",
    )

    check(
        random["evaluation_seed"].tolist()
        == expected_seeds,
        "Random evaluation seed mismatch",
    )

    check(
        random["episode_length"].eq(200).all(),
        "Unexpected random episode length",
    )

    check(
        np.isfinite(random["episode_return"]).all(),
        "Invalid random returns",
    )

    reference = benchmark["reference"]

    rows = [
        {
            "policy": "Zoo reference",
            "mean_return": reference["mean_return"],
            "sd": reference["episode_sd"],
            "sd_unit": "episode",
            "episodes": reference["evaluation_episodes"],
            "paired_gain_vs_random": np.nan,
        },
        {
            "policy": "Random",
            "mean_return": random["episode_return"].mean(),
            "sd": random["episode_return"].std(ddof=0),
            "sd_unit": "episode",
            "episodes": len(random),
            "paired_gain_vs_random": np.nan,
        },
    ]

    policy_means = []
    gains = []

    for seed in seeds:
        frame, path = read_source_csv(
            config,
            manifest,
            "benchmark",
            f"evaluation/ppo_seed_{seed}.csv",
        )

        inputs.append(path)

        check(
            len(frame) == episodes,
            f"Incorrect evaluation count: {seed}",
        )

        check(
            frame["evaluation_seed"].tolist()
            == expected_seeds,
            f"Evaluation seed mismatch: {seed}",
        )

        check(
            frame["episode_length"].eq(200).all(),
            f"Unexpected episode length: {seed}",
        )

        check(
            np.allclose(
                frame[initial_columns].to_numpy(),
                random[initial_columns].to_numpy(),
                atol=1e-12,
                rtol=0,
            ),
            f"Initial state mismatch: {seed}",
        )

        returns = frame["episode_return"]

        check(
            np.isfinite(returns).all(),
            f"Invalid evaluation returns: {seed}",
        )

        difference = (
            returns - random["episode_return"]
        )

        check(
            np.allclose(
                difference,
                frame["return_difference_vs_random"],
                atol=1e-6,
                rtol=0,
            ),
            f"Paired return mismatch: {seed}",
        )

        policy_means.append(returns.mean())
        gains.append(difference.mean())

        rows.append(
            {
                "policy": f"PPO {seed}",
                "mean_return": returns.mean(),
                "sd": returns.std(ddof=0),
                "sd_unit": "episode",
                "episodes": len(frame),
                "paired_gain_vs_random": difference.mean(),
            }
        )

    mean = float(np.mean(policy_means))
    sd = float(np.std(policy_means, ddof=1))

    rows.append(
        {
            "policy": "PPO aggregate",
            "mean_return": mean,
            "sd": sd,
            "sd_unit": "training seed",
            "episodes": episodes * len(seeds),
            "paired_gain_vs_random": np.mean(gains),
        }
    )

    published = reference["mean_return"]

    discrepancy = (
        100 * abs(mean - published) / abs(published)
    )

    print("\nBENCHMARK REPRODUCTION")
    print(f"Published mean: {published:.6f}")
    print(f"Reproduced mean: {mean:.6f}")
    print(f"Between-seed SD: {sd:.6f}")
    print(f"Relative discrepancy: {discrepancy:.6f}%")
    print(f"Paired mean gain vs random: {np.mean(gains):.6f}")

    return pd.DataFrame(rows)


def settings_table(benchmark, master, environment, registry):
    training = master["training"]
    ppo = training["ppo"]
    policy = training["policy"]

    members = registry["members"]

    budgets = {
        member["training_summary"]["actual_timesteps"]
        for member in members
    }

    check(
        budgets == {251904},
        "Unequal glucose training budgets",
    )

    check(
        len(members)
        == master["replicates"] * master["members"],
        "Inconsistent ensemble design",
    )

    log = RESEARCH_LOG.read_text(
        encoding="utf-8"
    )

    documented_settings = [
        "1024 / 10",
        "0.9 / 0.95",
        "0.001 / 0.2",
        "4 / DummyVecEnv",
    ]

    for setting in documented_settings:
        check(
            setting in log,
            f"Benchmark setting absent from log: {setting}",
        )

    seeds = sorted(
        member["seed"]
        for member in members
    )

    rows = [
        [
            "Algorithm",
            benchmark["algorithm"].upper(),
            "PPO",
        ],
        [
            "Environment",
            benchmark["environment"],
            "SimGlucose",
        ],
        [
            "Training policies",
            len(benchmark["training_seeds"]),
            len(members),
        ],
        [
            "Training seeds",
            ", ".join(
                map(str, benchmark["training_seeds"])
            ),
            f"{min(seeds)}--{max(seeds)}",
        ],
        [
            "Requested transitions",
            benchmark["training_timesteps"],
            training["total_timesteps"],
        ],
        [
            "Actual transitions",
            102400,
            next(iter(budgets)),
        ],
        [
            "Rollout steps",
            1024,
            ppo["n_steps"],
        ],
        [
            "Epochs",
            10,
            ppo["n_epochs"],
        ],
        [
            "Discount factor",
            0.9,
            ppo["gamma"],
        ],
        [
            "GAE lambda",
            0.95,
            ppo["gae_lambda"],
        ],
        [
            "Learning rate",
            0.001,
            ppo["learning_rate"],
        ],
        [
            "Clip range",
            0.2,
            ppo["clip_range"],
        ],
        [
            "Device",
            benchmark["device"],
            training["device"],
        ],
        [
            "CPU threads",
            benchmark["num_threads"],
            training["torch_threads"],
        ],
        [
            "Observation history",
            "Not applicable",
            environment["history_steps"],
        ],
        [
            "Actor layers",
            "Zoo configuration",
            str(policy["actor_layers"]),
        ],
        [
            "Critic layers",
            "Zoo configuration",
            str(policy["critic_layers"]),
        ],
        [
            "Activation",
            "Zoo configuration",
            policy["activation"],
        ],
        [
            "Reward",
            "Environment reward",
            environment["reward"],
        ],
        [
            "Sensor",
            "Not applicable",
            environment["sensor"],
        ],
        [
            "Pump",
            "Not applicable",
            environment["pump"],
        ],
    ]

    return pd.DataFrame(
        rows,
        columns=[
            "Setting",
            "Pendulum",
            "Glucose",
        ],
    )


def compute_table(config, manifest, registry, inputs):
    benchmark_directory = (
        ROOT / config["sources"]["benchmark"]
    )

    training_path = (
        benchmark_directory
        / "analysis"
        / "training_summary.csv"
    )

    check(
        training_path.is_file(),
        "Missing benchmark training summary",
    )

    check(
        sha256(training_path)
        == EXPECTED_TRAINING_SUMMARY_SHA256,
        "Benchmark training summary hash mismatch",
    )

    inputs.append(training_path)

    benchmark = pd.read_csv(training_path)

    check(
        sorted(benchmark["seed"].tolist())
        == [101, 201, 301],
        "Unexpected benchmark seeds",
    )

    check(
        benchmark["actual_timesteps"].eq(102400).all(),
        "Unexpected Pendulum training budget",
    )

    main = pd.DataFrame(
        [
            member["training_summary"]
            for member in registry["members"]
        ]
    )

    recovery, recovery_path = read_source_csv(
        config,
        manifest,
        "recovery_summary",
        "recovery_training_registry.csv",
    )

    inputs.append(recovery_path)

    registered_compute, compute_path = read_source_csv(
        config,
        manifest,
        "recovery_summary",
        "recovery_compute_summary.csv",
    )

    inputs.append(compute_path)

    check(
        len(main) == 25,
        "Unexpected original policy count",
    )

    check(
        len(recovery) == 30,
        "Unexpected recovery policy count",
    )

    check(
        recovery["checkpoint_sha256"].nunique() == 30,
        "Duplicate recovery checkpoints",
    )

    check(
        recovery["actual_timesteps"].sum()
        == registered_compute["transitions"].sum(),
        "Recovery transition mismatch",
    )

    check(
        np.isclose(
            recovery["training_runtime_seconds"].sum(),
            registered_compute["runtime_seconds"].sum(),
            atol=1e-6,
            rtol=0,
        ),
        "Recovery runtime mismatch",
    )

    rows = []

    stages = [
        (
            "Pendulum",
            benchmark,
            "runtime_seconds",
        ),
        (
            "Main glucose",
            main,
            "training_runtime_seconds",
        ),
        (
            "Recovery",
            recovery,
            "training_runtime_seconds",
        ),
    ]

    for name, frame, runtime_column in stages:
        check(
            frame[runtime_column].gt(0).all(),
            f"Invalid training runtime: {name}",
        )

        rows.append(
            {
                "stage": name,
                "policies": len(frame),
                "transitions": int(
                    frame["actual_timesteps"].sum()
                ),
                "worker_hours": (
                    frame[runtime_column].sum() / 3600
                ),
            }
        )

    frame = pd.DataFrame(rows)

    total = {
        "stage": "Total",
        "policies": int(frame["policies"].sum()),
        "transitions": int(frame["transitions"].sum()),
        "worker_hours": frame["worker_hours"].sum(),
    }

    return pd.concat(
        [frame, pd.DataFrame([total])],
        ignore_index=True,
    )


def environment_table(benchmark, registry, environment):
    members = registry["members"]

    python_versions = {
        member["python_version"].split()[0]
        for member in members
    }

    torch_versions = {
        member["torch_version"]
        for member in members
    }

    commits = {
        member["training_commit"]
        for member in members
    }

    check(
        len(python_versions) == 1,
        "Different Python training versions",
    )

    check(
        len(torch_versions) == 1,
        "Different PyTorch training versions",
    )

    check(
        len(commits) == 1,
        "Different main training revisions",
    )

    packages = {}

    for line in LOCK.read_text(
        encoding="utf-8"
    ).splitlines():
        if "==" in line:
            name, version = line.split("==", 1)

            packages[
                name.lower().replace("_", "-")
            ] = version

    log = RESEARCH_LOG.read_text(
        encoding="utf-8"
    )

    check(
        "Intel Core i7-13700H" in log,
        "CPU information absent from research log",
    )

    check(
        "0.2.11" in log,
        "SimGlucose version absent from research log",
    )

    patients = read_json(
        ROOT / environment["patient_manifest"]
    )

    patient_groups = [
        patients["train"],
        patients["validation"],
        *patients["test"].values(),
    ]

    all_patients = [
        patient
        for group in patient_groups
        for patient in group
    ]

    check(
        len(all_patients) == len(set(all_patients)) == 30,
        "Patient overlap or missing patients",
    )

    scenarios = read_json(
        ROOT / environment["scenario_manifest"]
    )

    partitions = ["train", "validation", "test"]

    seed_sets = {
        partition: set(
            range(
                scenarios[partition]["seed_start"],
                scenarios[partition]["seed_stop_exclusive"],
            )
        )
        for partition in partitions
    }

    for i, first in enumerate(partitions):
        for second in partitions[i + 1:]:
            check(
                seed_sets[first].isdisjoint(
                    seed_sets[second]
                ),
                f"Scenario overlap: {first}/{second}",
            )

    rows = [
        ["CPU", "Intel Core i7-13700H"],
        ["Training Python", next(iter(python_versions))],
        ["Training PyTorch", next(iter(torch_versions))],
        ["Stable-Baselines3", packages["stable-baselines3"]],
        ["Gymnasium", packages["gymnasium"]],
        ["SimGlucose", "0.2.11"],
        ["Zoo revision", benchmark["zoo_revision"]],
        ["Main training revision", next(iter(commits))],
        ["Training patients", len(patients["train"])],
        ["Validation patients", len(patients["validation"])],
        [
            "Held-out patients",
            sum(
                len(group)
                for group in patients["test"].values()
            ),
        ],
        ["Episode horizon (min)", environment["horizon_minutes"]],
        ["Sensor", environment["sensor"]],
        ["Pump", environment["pump"]],
    ]

    return pd.DataFrame(
        rows,
        columns=["Setting", "Value"],
    )


def main():
    print("REPRODUCTION AND COMPUTE TABLES\n")

    config, manifest = load_publication()

    benchmark_path = verified_source(
        config,
        manifest,
        "benchmark",
        "config.json",
    )

    benchmark = read_json(benchmark_path)

    registry_path = (
        ROOT / config["sources"]["ensemble_registry"]
    )

    record = manifest["individual_files"][
        "ensemble_registry"
    ]

    check(
        sha256(registry_path) == record["sha256"],
        "Main registry hash mismatch",
    )

    registry = read_json(registry_path)

    check(
        sha256(MASTER) == registry["master_sha256"],
        "Main training configuration mismatch",
    )

    master = read_json(MASTER)

    seed_manifest = ROOT / master["seed_manifest"]

    check(
        sha256(seed_manifest)
        == registry["seed_manifest_sha256"],
        "Ensemble seed manifest mismatch",
    )

    environment = read_json(ENVIRONMENT)

    inputs = [
        benchmark_path,
        registry_path,
        MASTER,
        ENVIRONMENT,
        seed_manifest,
        LOCK,
        RESEARCH_LOG,
        ROOT / environment["patient_manifest"],
        ROOT / environment["scenario_manifest"],
    ]

    settings = settings_table(
        benchmark,
        master,
        environment,
        registry,
    )

    reproduction = benchmark_results(
        config,
        manifest,
        benchmark,
        inputs,
    )

    compute = compute_table(
        config,
        manifest,
        registry,
        inputs,
    )

    software = environment_table(
        benchmark,
        registry,
        environment,
    )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {}

    save_table(
        settings,
        "T1_settings",
        outputs,
    )

    save_table(
        reproduction,
        "T2a_benchmark",
        outputs,
    )

    save_table(
        compute,
        "T4_compute",
        outputs,
    )

    save_table(
        software,
        "T4b_environment",
        outputs,
    )

    provenance = {
        "generated_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "git_commit": git_output(
            "rev-parse",
            "HEAD",
        ),
        "git_status": git_output(
            "status",
            "--short",
        ),
        "script_sha256": sha256(
            Path(__file__).resolve()
        ),
        "publication_manifest_sha256": sha256(
            MANIFEST_PATH
        ),
        "publication_config_sha256": sha256(
            CONFIG_PATH
        ),
        "python_version": platform.python_version(),
        "input_sha256": {
            relative(path): sha256(path)
            for path in inputs
        },
        "output_sha256": outputs,
    }

    provenance_path = (
        OUTPUT / "reproduction_table_provenance.json"
    )

    provenance_path.write_text(
        json.dumps(provenance, indent=4),
        encoding="utf-8",
    )

    print("\nEXPERIMENTAL SETTINGS")
    print(settings.to_string(index=False))

    print("\nBENCHMARK RESULTS")
    print(reproduction.to_string(index=False))

    print("\nCOMPUTATIONAL EXPENDITURE")
    print(compute.to_string(index=False))

    print("\nREPRODUCIBILITY")
    print(software.to_string(index=False))

    print("\nPatient separation verified")
    print("Scenario separation verified")

    print(
        "\nREPRODUCTION TABLE GENERATION COMPLETE"
    )


if __name__ == "__main__":
    main()
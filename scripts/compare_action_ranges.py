import copy
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1001, 1006, 1011)
NEW_RUNS = {
    1001: "20261215T122904971212Z",
    1006: "20261215T122918070902Z",
    1011: "20261215T122927978837Z",
}

METRICS = [
    "tir_pct",
    "tbr_70_pct",
    "tbr_54_pct",
    "tar_180_pct",
    "tar_250_pct",
    "termination_pct",
    "completion_pct",
    "total_insulin_u",
    "cumulative_reward",
    "upper_saturation_pct",
    "lower_saturation_pct",
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def audit_training(old, new, seed):
    for path in (old, new):
        status = read(path / "status.json")
        summary = read(path / "summary.json")
        assert status["status"] == "completed"
        assert summary["actual_timesteps"] == 251904
        assert summary["seed"] == seed
        assert (path / "final_model.zip").is_file()

    old_cfg = read(old / "experiment_config.json")
    new_cfg = read(new / "experiment_config.json")
    expected = copy.deepcopy(old_cfg["training"])
    expected["policy"]["log_std_init"] = -2.3

    assert expected == new_cfg["training"]

    old_env = read(old / "environment_config.json")
    new_env = read(new / "environment_config.json")

    assert old_env["learned_action_max"] == 0.1

    expected_env = copy.deepcopy(old_env)
    expected_env["learned_action_max"] = 0.3

    assert expected_env == new_env
    assert old_env["partition"] == "train"
    assert new_env["partition"] == "train"
    assert old_cfg["validation"] == new_cfg["validation"]
    assert old_cfg["validation"]["partition"] == "validation"

    print(f"Seed {seed}: training configuration audit PASSED")


def completed_evaluation(run):
    completed = []
    for status in (run / "evaluation").glob("*/status.json"):
        if read(status)["status"] == "completed":
            completed.append(status.parent)

    if len(completed) > 1:
        raise ValueError(
            f"Multiple completed evaluations: {run}"
        )

    return completed[0] if completed else None


def evaluate(job):
    seed, arm, run = job
    directory = completed_evaluation(run)

    if directory is None:
        print(f"Evaluating {seed}, {arm}", flush=True)

        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.evaluate_glucose",
                "--run-dir",
                str(run),
            ],
            cwd=ROOT,
            check=True,
        )

        directory = completed_evaluation(run)

    if directory is None:
        raise RuntimeError(f"No completed evaluation: {run}")

    return seed, arm, run, directory

def load_results(seed, arm, run, directory):
    config = read(run / "experiment_config.json")
    env = read(run / "environment_config.json")
    episodes = pd.read_csv(directory / "episodes.csv")
    expected_pairs = {
        (patient, scenario)
        for patient in ("adult#004", "adult#005")
        for scenario in config["validation"]["episode_seeds"]
    }
    for controller, group in episodes.groupby("controller"):
        actual = set(zip(
            group["patient_name"],
            group["episode_seed"],
        ))

        assert actual == expected_pairs
        assert len(group) == len(expected_pairs)

    flags = (
        episodes["terminated"].astype(str).str.lower()
        .map({
            "true": 1.0,
            "false": 0.0,
            "1": 1.0,
            "0": 0.0,
        })
    )

    assert flags.notna().all()
    episodes["termination_pct"] = 100 * flags
    episodes["training_seed"] = seed
    episodes["arm"] = arm
    ppo = episodes[
        episodes["controller"] == "ppo"
    ].copy()
    assert len(ppo) == len(expected_pairs)
    steps = pd.read_csv(
        directory / "steps.csv",
        usecols=[
            "controller",
            "patient_name",
            "episode_seed",
            "requested_basal",
            "requested_bolus",
        ],
    )

    steps = steps[steps["controller"] == "ppo"].copy()
    assert np.allclose(steps["requested_bolus"], 0.0)
    assert len(steps) == ppo["completed_steps"].sum()
    cap = env["learned_action_max"]
    steps["upper_saturation_pct"] = 100 * np.isclose(
        steps["requested_basal"],
        cap,
        rtol=0,
        atol=1e-7,
    )

    steps["lower_saturation_pct"] = 100 * np.isclose(
        steps["requested_basal"],
        0.0,
        rtol=0,
        atol=1e-7,
    )

    keys = ["patient_name", "episode_seed"]
    saturation = steps.groupby(keys, as_index=False)[[
        "upper_saturation_pct",
        "lower_saturation_pct",
    ]].mean()

    ppo = ppo.merge(
        saturation,
        on=keys,
        validate="one_to_one",
    )

    assert len(ppo) == len(expected_pairs)
    assert np.isfinite(ppo[METRICS].to_numpy(float)).all()
    evidence = {
        "seed": seed,
        "arm": arm,
        "training_run": str(run.relative_to(ROOT)),
        "evaluation_run": str(directory.relative_to(ROOT)),
        "checkpoint_sha256": digest(run / "final_model.zip"),
        "episodes_sha256": digest(directory / "episodes.csv"),
        "steps_sha256": digest(directory / "steps.csv"),
    }

    return episodes, ppo, evidence


def main():
    index = read(
        ROOT / "results/processed/EXP-1/checkpoint_index.json"
    )

    original = {
        r["seed"]: ROOT / r["run_directory"]
        for r in index["members"]
        if r["seed"] in SEEDS
    }

    assert set(original) == set(SEEDS)
    jobs = []

    for seed in SEEDS:
        new = (
            ROOT / "results/raw/EXP-5B"
            / f"seed_{seed}" / NEW_RUNS[seed]
        )

        audit_training(original[seed], new, seed)
        jobs.extend([
            (seed, "range_01", original[seed]),
            (seed, "range_03", new),
        ])

    with ThreadPoolExecutor(max_workers=3) as pool:
        evaluated = list(pool.map(evaluate, jobs))
    all_frames = []
    ppo_frames = []
    provenance = []

    for result in evaluated:
        episodes, ppo, evidence = load_results(*result)

        all_frames.append(episodes)
        ppo_frames.append(ppo)
        provenance.append(evidence)

    all_data = pd.concat(all_frames, ignore_index=True)
    ppo = pd.concat(ppo_frames, ignore_index=True)

    keys = [
        "training_seed",
        "patient_name",
        "episode_seed",
    ]

    old = ppo[ppo["arm"] == "range_01"]
    new = ppo[ppo["arm"] == "range_03"]

    paired = new.merge(
        old,
        on=keys,
        suffixes=("_new", "_old"),
        validate="one_to_one",
    )

    assert len(paired) == 60

    differences = paired[keys].copy()

    for metric in METRICS:
        differences[metric] = (
            paired[metric + "_new"]
            - paired[metric + "_old"]
        )

    seed_means = ppo.groupby(
        ["training_seed", "arm"],
        as_index=False,
    )[METRICS].mean()

    patient_means = ppo.groupby(
        ["training_seed", "arm", "patient_name"],
        as_index=False,
    )[METRICS].mean()

    overall = seed_means.groupby("arm")[METRICS].mean()

    seed_differences = differences.groupby(
        "training_seed"
    )[METRICS].mean()

    controller_means = all_data.groupby(
        ["training_seed", "arm", "controller"],
        as_index=False,
    )[[
        "tir_pct",
        "tbr_70_pct",
        "tbr_54_pct",
        "termination_pct",
        "completion_pct",
    ]].mean()

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    out = ROOT / "results/processed/EXP-5B" / run_id
    out.mkdir(parents=True, exist_ok=False)

    tables = {
        "all_episodes.csv": all_data,
        "ppo_episodes.csv": ppo,
        "seed_means.csv": seed_means,
        "patient_means.csv": patient_means,
        "paired_differences.csv": differences,
        "seed_differences.csv": seed_differences,
        "overall_means.csv": overall,
        "controller_means.csv": controller_means,
    }

    for name, table in tables.items():
        table.to_csv(out / name)

    (out / "provenance.json").write_text(
        json.dumps({
            "analysis_script_sha256": digest(Path(__file__)),
            "runs": provenance,
        }, indent=4),
        encoding="utf-8",
    )

    print("\nPER-SEED PERFORMANCE")
    print(seed_means.round(4).to_string(index=False))

    print("\nPER-PATIENT PERFORMANCE")
    print(patient_means.round(4).to_string(index=False))

    print("\nOVERALL PERFORMANCE")
    print(overall.round(4).to_string())

    print("\nPAIRED DIFFERENCES: NEW MINUS ORIGINAL")
    print(seed_differences.round(4).to_string())

    print("\nALL CONTROLLER COMPARISONS")
    print(controller_means.round(4).to_string(index=False))

    print("\nSaved:", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
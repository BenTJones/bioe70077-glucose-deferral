"""Verify recovery statistics against saved experimental records."""

import numpy as np
import pandas as pd

from scripts.verify_recovery_mechanisms import (
    ROOT,
    CONFIG,
    MECHANISM_RUN,
    load_json,
    main as verify_integrity,
)


POLICY = "policy_id"

EPISODE_KEYS = [
    "policy_id",
    "patient_name",
    "episode_seed",
]

PATIENT_KEYS = [
    "policy_id",
    "patient_name",
]

EXPECTED_TRANSITIONS = 12_847_104
EXPECTED_DECISIONS = 284_763
EXPECTED_ROLLOUTS = 6_273

STANDARD_BUDGET = 251_904
LONG_BUDGET = 2_015_232
ROLLOUT_LENGTH = 2_048

ATOL = 1e-8


def check(condition, message):

    if not condition:
        raise RuntimeError(message)


def close(actual, expected, label, allow_nan=False):

    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)

    if not allow_nan:

        check(
            np.isfinite(actual).all()
            and np.isfinite(expected).all(),
            f"Non-finite values: {label}",
        )

    else:

        check(
            not np.isinf(actual).any()
            and not np.isinf(expected).any(),
            f"Infinite values: {label}",
        )

    try:

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=0,
            atol=ATOL,
            equal_nan=allow_nan,
        )

    except AssertionError as error:

        raise RuntimeError(
            f"Numerical mismatch: {label}\n{error}"
        ) from error


def read_csv(directory, filename):

    path = directory / filename

    if not path.is_file():
        raise FileNotFoundError(path)

    frame = pd.read_csv(path)

    check(
        not frame.empty,
        f"Empty CSV: {filename}",
    )

    return frame


def verify_unique(frame, keys, label):

    check(
        not frame[keys].isna().any().any(),
        f"Missing identifiers: {label}",
    )

    duplicates = frame.duplicated(
        subset=keys,
        keep=False,
    )

    if duplicates.any():

        example = frame.loc[
            duplicates,
            keys,
        ].head()

        raise RuntimeError(
            f"Duplicate identifiers: {label}\n"
            f"{example.to_string(index=False)}"
        )


def verify_policy_set(frame, registry, label):

    check(
        not frame[POLICY].isna().any(),
        f"Missing policy ID: {label}",
    )

    check(
        set(frame[POLICY]) == set(registry[POLICY]),
        f"Policy set mismatch: {label}",
    )


def verify_registry(registry, policies, expected_policies):

    print("\nPOLICY REGISTRY")

    verify_unique(
        registry,
        [POLICY],
        "training registry",
    )

    verify_unique(
        registry,
        ["checkpoint_sha256"],
        "final checkpoint hashes",
    )

    verify_unique(
        registry,
        ["training_run"],
        "training runs",
    )

    verify_unique(
        policies,
        [POLICY],
        "policy results",
    )

    check(
        len(registry) == expected_policies,
        "Unexpected number of training policies",
    )

    verify_policy_set(
        policies,
        registry,
        "policy results",
    )

    joined = registry.merge(
        policies,
        on=POLICY,
        how="inner",
        validate="one_to_one",
        suffixes=("_registry", "_results"),
    )

    for column in [
        "checkpoint_sha256",
        "training_seed",
        "origin_experiment",
        "actual_timesteps",
    ]:

        check(
            (
                joined[f"{column}_registry"]
                == joined[f"{column}_results"]
            ).all(),
            f"Registry mismatch: {column}",
        )

    check(
        registry["checkpoint_sha256"]
        .str.fullmatch(r"[0-9a-f]{64}")
        .all(),
        "Invalid checkpoint hash format",
    )

    budgets = registry["actual_timesteps"]

    check(
        (budgets == STANDARD_BUDGET).sum() == 27,
        "Unexpected standard-budget policy count",
    )

    check(
        (budgets == LONG_BUDGET).sum() == 3,
        "Unexpected long-budget policy count",
    )

    check(
        (
            (registry["origin_experiment"] == "EXP-7H")
            == (budgets == LONG_BUDGET)
        ).all(),
        "Incorrect extended-budget assignment",
    )

    check(
        budgets.sum() == EXPECTED_TRANSITIONS,
        "Total training transition mismatch",
    )

    runtime = registry["training_runtime_seconds"]

    check(
        np.isfinite(runtime).all()
        and (runtime > 0).all(),
        "Invalid training runtime",
    )

    close(
        registry["worker_hours"],
        runtime / 3600.0,
        "worker-hour conversion",
    )

    close(
        joined["worker_hours_registry"],
        joined["worker_hours_results"],
        "policy worker hours",
    )

    print("  Unique policies:", len(registry))
    print(
        "  Unique checkpoints:",
        registry["checkpoint_sha256"].nunique(),
    )
    print(
        "  Training transitions:",
        int(budgets.sum()),
    )
    print(
        "  Training worker-hours:",
        f"{registry['worker_hours'].sum():.6f}",
    )

    print("\n  Training budgets by experiment")

    print(
        registry.groupby("origin_experiment")
        .agg(
            policies=("policy_id", "size"),
            transitions=("actual_timesteps", "sum"),
            worker_hours=("worker_hours", "sum"),
        )
        .round(6)
        .to_string()
    )


def verify_validation_grid(
    episodes,
    registry,
    recovery_config,
    horizon,
):

    print("\nVALIDATION GRID")

    verify_unique(
        episodes,
        EPISODE_KEYS,
        "validation episodes",
    )

    verify_policy_set(
        episodes,
        registry,
        "validation episodes",
    )

    patients = recovery_config["validation_patients"]
    seeds = recovery_config["validation_episode_seeds"]

    check(
        len(set(patients)) == len(patients),
        "Duplicate validation patients in configuration",
    )

    check(
        len(set(seeds)) == len(seeds),
        "Duplicate validation seeds in configuration",
    )

    expected = pd.MultiIndex.from_product(
        [
            registry[POLICY],
            patients,
            seeds,
        ],
        names=EPISODE_KEYS,
    )

    observed = pd.MultiIndex.from_frame(
        episodes[EPISODE_KEYS]
    )

    check(
        expected.difference(observed).empty,
        "Missing validation episodes",
    )

    check(
        observed.difference(expected).empty,
        "Unexpected validation episodes",
    )

    check(
        len(episodes) == len(expected),
        "Validation episode count mismatch",
    )

    check(
        (episodes["expected_steps"] == horizon).all(),
        "Unexpected validation horizon",
    )

    completed = episodes["completed_steps"]

    check(
        completed.between(1, horizon).all()
        and (completed % 1 == 0).all(),
        "Invalid completed-step counts",
    )

    check(
        completed.sum() == EXPECTED_DECISIONS,
        "Observed decision count mismatch",
    )

    pairing_columns = [
        "gymnasium_seed",
        "initial_bg",
        "patient_component_seed",
        "sensor_component_seed",
        "scenario_component_seed",
    ]

    check(
        not episodes[pairing_columns].isna().any().any(),
        "Missing scenario pairing information",
    )

    pairing = episodes.groupby(
        ["patient_name", "episode_seed"]
    )[pairing_columns].nunique()

    check(
        pairing.eq(1).all().all(),
        "Unpaired validation scenarios",
    )

    patient_split = load_json(
        ROOT / "manifests/patient_splits.json"
    )

    scenario_split = load_json(
        ROOT / "manifests/scenario_splits.json"
    )

    training_patients = set(patient_split["train"])

    validation_patients = set(
        patient_split["validation"]
    )

    test_patients = {
        patient
        for cohort in patient_split["test"].values()
        for patient in cohort
    }

    check(
        set(patients) == validation_patients,
        "Unexpected validation patient set",
    )

    check(
        training_patients.isdisjoint(validation_patients)
        and training_patients.isdisjoint(test_patients)
        and validation_patients.isdisjoint(test_patients),
        "Patient partition overlap",
    )

    banks = {}

    for partition in ["train", "validation", "test"]:

        definition = scenario_split[partition]

        banks[partition] = set(
            range(
                definition["seed_start"],
                definition["seed_stop_exclusive"],
            )
        )

    check(
        banks["train"].isdisjoint(banks["validation"])
        and banks["train"].isdisjoint(banks["test"])
        and banks["validation"].isdisjoint(banks["test"]),
        "Scenario partition overlap",
    )

    check(
        set(seeds).issubset(banks["validation"]),
        "Non-validation scenario detected",
    )

    print("  Validation patients:", patients)
    print("  Scenarios per patient:", len(seeds))
    print("  Validation episodes:", len(episodes))
    print("  Observed decisions:", int(completed.sum()))

    print(
        "  Missing decisions:",
        int(len(episodes) * horizon - completed.sum()),
    )

    print(
        "  Aggregate completion (%):",
        f"{100 * completed.sum() / (len(episodes) * horizon):.6f}",
    )

    print("  PASS  Scenario pairing")
    print("  PASS  Patient partition disjointness")
    print("  PASS  Scenario partition disjointness")


def verify_episode_metrics(episodes, horizon):

    print("\nEPISODE METRICS")

    steps = episodes["completed_steps"]

    close(
        episodes["completion_pct"],
        100.0 * steps / horizon,
        "episode completion",
    )

    close(
        episodes["elapsed_minutes"],
        3.0 * steps,
        "elapsed minutes",
    )

    close(
        episodes["missing_minutes"],
        3.0 * (horizon - steps),
        "missing minutes",
    )

    metrics = [
        "tir",
        "tbr_70",
        "tbr_54",
        "tar_180",
        "tar_250",
    ]

    for metric in metrics:

        counts = episodes[f"{metric}_count"]

        check(
            counts.between(0, steps).all()
            and (counts % 1 == 0).all(),
            f"Invalid counts: {metric}",
        )

        observed = 100.0 * counts / steps

        lower = 100.0 * counts / horizon

        upper = (
            100.0 * (counts + horizon - steps)
            / horizon
        )

        close(
            episodes[f"{metric}_pct"],
            observed,
            f"{metric} observed percentage",
        )

        close(
            episodes[f"{metric}_lower_pct"],
            lower,
            f"{metric} lower bound",
        )

        close(
            episodes[f"{metric}_upper_pct"],
            upper,
            f"{metric} upper bound",
        )

        close(
            upper - lower,
            100.0 - episodes["completion_pct"],
            f"{metric} missing-horizon width",
        )

        print(f"  PASS  {metric}")

    close(
        episodes["tir_count"]
        + episodes["tbr_70_count"]
        + episodes["tar_180_count"],
        steps,
        "glucose range count partition",
    )

    close(
        episodes["tir_pct"]
        + episodes["tbr_70_pct"]
        + episodes["tar_180_pct"],
        np.full(len(episodes), 100.0),
        "glucose percentage partition",
    )

    check(
        (
            episodes["tbr_54_count"]
            <= episodes["tbr_70_count"]
        ).all(),
        "Severe hypoglycaemia exceeds total hypoglycaemia",
    )

    check(
        (
            episodes["tar_250_count"]
            <= episodes["tar_180_count"]
        ).all(),
        "Severe hyperglycaemia exceeds total hyperglycaemia",
    )

    print("  PASS  Glucose range partition")
    print("  PASS  Severe glucose event subsets")

    print(
        "  Terminated episodes:",
        int(episodes["terminated"].sum()),
    )


def verify_policy_metrics(episodes, policies):

    print("\nPOLICY-LEVEL AGGREGATION")

    actual = policies.set_index(POLICY).sort_index()

    grouped = episodes.groupby(POLICY)

    metrics = [
        "tir_pct",
        "tbr_70_pct",
        "tbr_54_pct",
        "tar_180_pct",
        "tar_250_pct",
        "completion_pct",
        "mean_insulin_rate",
        "tir_lower_pct",
        "tir_upper_pct",
        "tbr_70_lower_pct",
        "tbr_70_upper_pct",
    ]

    calculated = grouped[metrics].mean().sort_index()

    for metric in metrics:

        close(
            actual[metric],
            calculated[metric],
            f"policy mean: {metric}",
        )

    close(
        actual["episodes"],
        grouped.size().sort_index(),
        "policy episode count",
    )

    close(
        actual["decisions"],
        grouped["completed_steps"].sum().sort_index(),
        "policy decision count",
    )

    close(
        actual["terminations"],
        grouped["terminated"].sum().sort_index(),
        "policy termination count",
    )

    patient_tbr = episodes.groupby(
        PATIENT_KEYS
    )["tbr_70_pct"].mean()

    worst_patient = patient_tbr.groupby(
        level=0
    ).max().sort_index()

    close(
        actual["worst_patient_tbr70_pct"],
        worst_patient,
        "worst-patient TBR70",
    )

    print("  PASS  Equal-episode outcome weighting")
    print("  PASS  Policy-level sensitivity bounds")
    print("  PASS  Policy termination accounting")
    print("  PASS  Worst-patient TBR70")


def verify_competence(policies):

    print("\nRECOVERY COMPETENCE")

    required = [
        "tir_pct",
        "tbr_70_pct",
        "worst_patient_tbr70_pct",
        "terminations",
        "completion_pct",
        "initial_tir_pct",
        "random_tir_pct",
    ]

    check(
        np.isfinite(
            policies[required].to_numpy(dtype=float)
        ).all(),
        "Missing competence inputs",
    )

    criteria = pd.DataFrame(
        {
            "TIR >= 70%": (
                policies["tir_pct"] >= 70.0
            ),
            "TBR70 <= 10%": (
                policies["tbr_70_pct"] <= 10.0
            ),
            "Worst patient TBR70 <= 20%": (
                policies["worst_patient_tbr70_pct"] <= 20.0
            ),
            "Zero terminations": (
                policies["terminations"] == 0
            ),
            "Full completion": np.isclose(
                policies["completion_pct"],
                100.0,
                atol=ATOL,
                rtol=0,
            ),
            "Beat initial TIR": (
                policies["tir_pct"]
                > policies["initial_tir_pct"]
            ),
            "Beat mapping-specific random TIR": (
                policies["tir_pct"]
                > policies["random_tir_pct"]
            ),
        }
    )

    calculated = criteria.all(axis=1)

    check(
        policies["passed_mapping_specific"].isin(
            [True, False]
        ).all(),
        "Invalid saved competence values",
    )

    check(
        (
            calculated
            == policies["passed_mapping_specific"]
        ).all(),
        "Competence classification mismatch",
    )

    necessary = (
        criteria["TIR >= 70%"]
        & criteria["TBR70 <= 10%"]
    )

    print(
        criteria.sum()
        .rename("policies_passing")
        .to_string()
    )

    print(
        "\n  Passing both pooled thresholds:",
        int(necessary.sum()),
    )

    print(
        "  Passing complete competence criteria:",
        int(calculated.sum()),
    )

    check(
        necessary.sum() == 0,
        "Unexpected pooled-threshold result",
    )

    check(
        calculated.sum() == 0,
        "Unexpected competence result",
    )


def verify_action_diagnostics(
    diagnostics,
    episodes,
    patients,
    registry,
):

    print("\nACTION DIAGNOSTICS")

    verify_unique(
        diagnostics,
        EPISODE_KEYS,
        "episode action diagnostics",
    )

    verify_unique(
        patients,
        PATIENT_KEYS,
        "patient action summaries",
    )

    verify_policy_set(
        diagnostics,
        registry,
        "episode action diagnostics",
    )

    verify_policy_set(
        patients,
        registry,
        "patient action summaries",
    )

    joined = diagnostics.merge(
        episodes,
        on=EPISODE_KEYS,
        how="outer",
        validate="one_to_one",
        indicator=True,
        suffixes=("_mechanism", "_source"),
    )

    check(
        joined["_merge"].eq("both").all(),
        "Mechanism and source episode mismatch",
    )

    for column in [
        "experiment",
        "condition",
        "training_seed",
        "terminated",
    ]:

        check(
            (
                joined[f"{column}_mechanism"]
                == joined[f"{column}_source"]
            ).all(),
            f"Episode metadata mismatch: {column}",
        )

    close(
        joined["decisions"],
        joined["completed_steps"],
        "mechanism decision counts",
    )

    close(
        joined["mean_action"],
        joined["mean_insulin_rate"],
        "mean applied insulin rate",
    )

    for metric in [
        "tir_pct",
        "tbr_70_pct",
        "tbr_54_pct",
        "tar_180_pct",
        "completion_pct",
    ]:

        close(
            joined[f"{metric}_mechanism"],
            joined[f"{metric}_source"],
            f"mechanism episode outcome: {metric}",
        )

    check(
        (diagnostics["reference_mean_action"] > 0).all(),
        "Non-positive reference rate",
    )

    close(
        diagnostics["ppo_reference_rate_ratio"],
        diagnostics["mean_action"]
        / diagnostics["reference_mean_action"],
        "PPO/reference insulin delivery ratio",
    )

    close(
        diagnostics["ppo_reference_rate_difference"],
        diagnostics["mean_action"]
        - diagnostics["reference_mean_action"],
        "PPO/reference insulin delivery difference",
    )

    positive = diagnostics["mean_action"] > 0

    close(
        diagnostics.loc[positive, "action_cv_pct"],
        100.0
        * diagnostics.loc[positive, "action_sd"]
        / diagnostics.loc[positive, "mean_action"],
        "action coefficient of variation",
    )

    close(
        diagnostics["action_change_per_100_mgdl"],
        100.0 * diagnostics["cgm_action_slope"],
        "CGM action slope scaling",
        allow_nan=True,
    )

    close(
        diagnostics["low_cgm_decisions"]
        + diagnostics["high_cgm_decisions"]
        + diagnostics["in_range_cgm_decisions"],
        diagnostics["decisions"],
        "CGM state counts",
    )

    correlation = diagnostics[
        "cgm_action_correlation"
    ].dropna()

    check(
        (correlation.abs() <= 1.0 + ATOL).all(),
        "Invalid Pearson correlation",
    )

    check(
        (
            diagnostics["action_max"]
            >= diagnostics["action_min"]
        ).all(),
        "Invalid action extrema",
    )

    metrics = [
        "mean_action",
        "action_sd",
        "action_cv_pct",
        "action_mean_abs_change",
        "cgm_action_correlation",
        "cgm_action_slope",
        "action_change_per_100_mgdl",
        "low_cgm_mean_action",
        "high_cgm_mean_action",
        "high_minus_low_action",
        "reference_mean_action",
        "ppo_reference_rate_ratio",
        "ppo_reference_rate_difference",
        "tir_pct",
        "tbr_70_pct",
        "tar_180_pct",
        "completion_pct",
    ]

    grouped = diagnostics.groupby(PATIENT_KEYS)

    calculated = grouped[metrics].mean().sort_index()

    actual = patients.set_index(
        PATIENT_KEYS
    ).sort_index()

    check(
        calculated.index.equals(actual.index),
        "Patient summary index mismatch",
    )

    for metric in metrics:

        close(
            actual[metric],
            calculated[metric],
            f"patient mean: {metric}",
            allow_nan=True,
        )

        valid_column = f"{metric}_valid_episodes"

        close(
            actual[valid_column],
            grouped[metric].count().sort_index(),
            f"valid episode count: {metric}",
        )

    close(
        actual["episodes"],
        grouped.size().sort_index(),
        "patient episode count",
    )

    close(
        actual["decisions"],
        grouped["decisions"].sum().sort_index(),
        "patient decision count",
    )

    close(
        actual["terminations"],
        grouped["terminated"].sum().sort_index(),
        "patient termination count",
    )

    constant = (
        diagnostics["action_min"]
        == diagnostics["action_max"]
    )

    print("  PASS  Episode outcome agreement")
    print("  PASS  Patient-level aggregation")
    print("  PASS  Valid episode accounting")
    print("  PASS  Insulin delivery ratios")
    print("  PASS  Action CV and slope scaling")

    print(
        "  Exactly constant-action episodes:",
        int(constant.sum()),
    )

    print(
        "  Patient-policy combinations:",
        len(patients),
    )


def verify_patient_findings(patients):

    print("\nPATIENT-SPECIFIC FINDINGS")

    adult004 = patients[
        patients["patient_name"] == "adult#004"
    ].copy()

    absolute = adult004[
        adult004["experiment"] != "EXP-7G"
    ]

    relative = adult004[
        adult004["experiment"] == "EXP-7G"
    ]

    check(
        len(absolute) == 27,
        "Unexpected absolute-policy count",
    )

    check(
        len(relative) == 3,
        "Unexpected relative-policy count",
    )

    hypoglycaemia = absolute["tbr_70_pct"] > 0

    above_reference = (
        absolute["ppo_reference_rate_ratio"] > 1.0
    )

    both = hypoglycaemia & above_reference

    print(
        "  Absolute policies with observed TBR70 > 0:",
        int(hypoglycaemia.sum()),
    )

    print(
        "  Absolute policies with rate ratio > 1:",
        int(above_reference.sum()),
    )

    print(
        "  Absolute policies satisfying both:",
        int(both.sum()),
    )

    print(
        "  Minimum absolute-policy ratio:",
        f"{absolute['ppo_reference_rate_ratio'].min():.6f}",
    )

    print(
        "  Maximum absolute-policy ratio:",
        f"{absolute['ppo_reference_rate_ratio'].max():.6f}",
    )

    check(
        both.all(),
        "Adult004 absolute-policy finding mismatch",
    )

    all_relative = patients[
        patients["experiment"] == "EXP-7G"
    ]

    close(
        all_relative["tbr_70_pct"],
        np.zeros(len(all_relative)),
        "relative mapping observed TBR70",
    )

    print("\n  Relative mapping results")

    print(
        all_relative[
            [
                "training_seed",
                "patient_name",
                "mean_action",
                "ppo_reference_rate_ratio",
                "tbr_70_pct",
                "tir_pct",
                "terminations",
                "completion_pct",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


def verify_learning(
    progress,
    learning,
    registry,
    learning_window,
):

    print("\nPPO LEARNING RECORDS")

    verify_unique(
        learning,
        [POLICY],
        "learning summary",
    )

    verify_unique(
        progress,
        [POLICY, "time/total_timesteps"],
        "training progress",
    )

    verify_policy_set(
        progress,
        registry,
        "training progress",
    )

    verify_policy_set(
        learning,
        registry,
        "learning summary",
    )

    check(
        len(progress) == EXPECTED_ROLLOUTS,
        "Unexpected rollout record count",
    )

    training = registry.set_index(POLICY)

    summary = learning.set_index(POLICY)

    for policy_id, group in progress.groupby(POLICY):

        budget = int(
            training.at[
                policy_id,
                "actual_timesteps",
            ]
        )

        expected = np.arange(
            ROLLOUT_LENGTH,
            budget + 1,
            ROLLOUT_LENGTH,
        )

        actual = group[
            "time/total_timesteps"
        ].to_numpy()

        close(
            actual,
            expected,
            f"rollout sequence: {policy_id}",
        )

        check(
            len(group) >= learning_window,
            f"Insufficient learning records: {policy_id}",
        )

        first = group.head(learning_window)
        last = group.tail(learning_window)

        row = summary.loc[policy_id]

        for label, column in [
            ("reward", "rollout/ep_rew_mean"),
            ("policy_std", "train/std"),
        ]:

            for prefix, window in [
                ("first", first),
                ("last", last),
            ]:

                values = window[column].dropna()

                check(
                    not values.empty,
                    f"Missing learning metric: {column}",
                )

                close(
                    row[f"{prefix}{learning_window}_{label}"],
                    values.mean(),
                    f"{prefix} window {label}: {policy_id}",
                )

    print(
        "  Verified policies:",
        len(registry),
    )

    print(
        "  Recorded rollout iterations:",
        len(progress),
    )

    print(
        "  Standard-budget iterations:",
        STANDARD_BUDGET // ROLLOUT_LENGTH,
    )

    print(
        "  Extended-budget iterations:",
        LONG_BUDGET // ROLLOUT_LENGTH,
    )

    print("  PASS  Rollout timestep sequences")
    print("  PASS  First and last learning windows")


def main():

    verify_integrity()

    config = load_json(CONFIG)

    recovery_config = load_json(
        ROOT / config["recovery_config"]
    )

    mechanism_directory = (
        ROOT
        / config["output_directory"]
        / MECHANISM_RUN
    )

    summary_directory = (
        ROOT / config["recovery_summary"]
    )

    registry = read_csv(
        summary_directory,
        "recovery_training_registry.csv",
    )

    policies = read_csv(
        summary_directory,
        "recovery_policy_results.csv",
    )

    episodes = read_csv(
        summary_directory,
        "recovery_unique_validation_episodes.csv",
    )

    diagnostics = read_csv(
        mechanism_directory,
        "episode_action_diagnostics.csv",
    )

    patients = read_csv(
        mechanism_directory,
        "patient_action_summary.csv",
    )

    learning = read_csv(
        mechanism_directory,
        "learning_summary.csv",
    )

    progress = read_csv(
        mechanism_directory,
        "training_progress.csv",
    )

    horizon = config["expected_horizon"]

    check(
        horizon == recovery_config["expected_horizon"],
        "Configuration horizon mismatch",
    )

    print("\nRECOVERY STATISTICAL VERIFICATION")

    verify_registry(
        registry,
        policies,
        config["expected_policies"],
    )

    verify_validation_grid(
        episodes,
        registry,
        recovery_config,
        horizon,
    )

    verify_episode_metrics(
        episodes,
        horizon,
    )

    verify_policy_metrics(
        episodes,
        policies,
    )

    verify_competence(policies)

    verify_action_diagnostics(
        diagnostics,
        episodes,
        patients,
        registry,
    )

    verify_patient_findings(patients)

    verify_learning(
        progress,
        learning,
        registry,
        config["learning_window"],
    )

    print("\nRECOVERY STATISTICAL CHECKS PASSED")


if __name__ == "__main__":
    main()
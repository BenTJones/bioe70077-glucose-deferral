import argparse
import hashlib
from datetime import datetime, timezone
from statistics import NormalDist
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from simglucose.actuator.pump import InsulinPump
from simglucose.controller.base import Action
from scripts.train_glucose import (
    root,
    load_json,
    save_json,
    load_experiment,
    build_model,
    collect_provenance,
    sha256,
)

from scripts.prep_recovery_action_space import build_configs

from scripts.eval_recovery_population import audit_training

from src.envs.simglucose_env import GlucoseControlEnv


def gaussian_nodes(count):

    normal = NormalDist()

    return np.array([
        normal.inv_cdf((i + 0.5) / count)
        for i in range(count)
    ])


def distribution_statistics(mean, std, mapping, pump, nodes):

    if not np.isfinite([mean, std]).all() or std <= 0:
        raise ValueError("Invalid Gaussian distribution")

    normal = NormalDist(mu=mean, sigma=std)

    raw = mean + std * nodes
    clipped = np.clip(raw, -1.0, 1.0)

    requested = np.array([
        mapping.to_rate([z])
        for z in clipped
    ])

    applied = np.array([
        pump.basal(float(rate))
        for rate in requested
    ])

    increment = float(
        pump._params["inc_basal"]
    ) / pump.U2PMOL

    quantisation_error = float(
        np.max(np.abs(applied - requested))
    )

    if quantisation_error > increment / 2 + 1e-10:
        raise RuntimeError(
            "Unexpected pump clipping or quantisation"
        )

    quantiles = {}

    for probability, label in (
        (0.05, "q05"),
        (0.50, "q50"),
        (0.95, "q95"),
    ):

        z = float(np.clip(
            normal.inv_cdf(probability),
            -1.0,
            1.0,
        ))

        rate = mapping.to_rate([z])

        quantiles[f"requested_{label}"] = rate
        quantiles[f"applied_{label}"] = float(
            pump.basal(rate)
        )

    lower = normal.cdf(-1.0)
    upper = 1.0 - normal.cdf(1.0)

    return {
        "normalised_mean": mean,
        "normalised_std": std,
        "requested_mean": float(requested.mean()),
        "requested_sd": float(requested.std(ddof=0)),
        "applied_mean": float(applied.mean()),
        "applied_sd": float(applied.std(ddof=0)),
        "lower_boundary_probability": lower,
        "upper_boundary_probability": upper,
        "boundary_probability": lower + upper,
        "maximum_quantisation_error": quantisation_error,
        **quantiles,
    }


def inspect_observation(model, env, observation, nodes):

    tensor, _ = model.policy.obs_to_tensor(observation)

    with torch.no_grad():

        distribution = (
            model.policy.get_distribution(tensor)
            .distribution
        )

    mean = float(distribution.mean.item())
    std = float(distribution.stddev.item())

    action, _ = model.predict(
        observation,
        deterministic=True,
    )

    deterministic_action = float(
        np.asarray(action).item()
    )

    if not np.isclose(
        deterministic_action,
        np.clip(mean, -1.0, 1.0),
        atol=1e-6,
        rtol=0,
    ):
        raise RuntimeError("Unexpected deterministic action")

    statistics = distribution_statistics(
        mean,
        std,
        env.action_mapping,
        env.sim.pump,
        nodes,
    )

    return {
        "observation_sha256": hashlib.sha256(
            np.asarray(
                observation,
                dtype=np.float32
            ).tobytes()
        ).hexdigest(),
        "deterministic_action": deterministic_action,
        "deterministic_rate": (
            env.action_mapping.to_rate(action)
        ),
        "policy_parameters": sum(
            p.numel()
            for p in model.policy.parameters()
            if p.requires_grad
        ),
        **statistics,
    }


def inspect_policy(
    path,
    condition,
    spec,
    source,
    nodes,
    control=None,
):

    experiment, env_config, env_path = (
        load_experiment(path)
    )

    training = experiment["training"]
    seed = training["seed"]

    if env_config["partition"] != "train":
        raise RuntimeError("Preflight requires training partition")

    torch.set_num_threads(training["torch_threads"])

    env = GlucoseControlEnv(env_config)

    try:

        if set(env.patients) != set(
            source["training_patients"]
        ):
            raise RuntimeError("Wrong training population")

        if control is not None:

            model = PPO.load(
                control["run"] / "initial_model.zip",
                device=training["device"],
            )

        else:

            monitored = Monitor(env)
            model = build_model(monitored, training)

            rate0 = training["policy"].get(
                "initial_action_rate"
            )

            if rate0 is not None:

                bias = float(
                    env.action_mapping.from_rate(rate0)[0]
                )

                with torch.no_grad():
                    model.policy.action_net.bias.fill_(bias)

        records = []

        settings = spec["preflight"]

        probe_steps = settings["observation_steps"]

        nominal_rate = 0.05

        for patient in env.patients:

            for episode_seed in settings["episode_seeds"]:

                observation, _ = env.reset(
                    seed=seed,
                    options={
                        "patient_name": patient,
                        "episode_seed": episode_seed,
                    },
                )

                for step in range(max(probe_steps) + 1):

                    if step in probe_steps:

                        records.append({
                            "condition": condition,
                            "training_seed": seed,
                            "patient_name": patient,
                            "episode_seed": episode_seed,
                            "observation_step": step,
                            **inspect_observation(
                                model,
                                env,
                                observation,
                                nodes,
                            ),
                        })

                    if step == max(probe_steps):
                        break

                    observation, _, terminated, truncated, _ = (
                        env.step_native(
                            Action(
                                basal=nominal_rate,
                                bolus=0.0,
                            )
                        )
                    )

                    if terminated or truncated:
                        raise RuntimeError(
                            "Diagnostic episode ended early"
                        )

        evidence = {
            "config_path": str(path.relative_to(root)),
            "config_sha256": sha256(path),
            "actor_output_bias": (
                model.policy.action_net.bias
                .detach().cpu().tolist()
            ),
            "provenance": collect_provenance(
                path,
                env_path,
                env_config,
            ),
        }

        if control is not None:

            evidence.update({
                "initial_checkpoint": str(
                    (
                        control["run"] / "initial_model.zip"
                    ).relative_to(root)
                ),
                "initial_checkpoint_sha256": (
                    control["initial_checkpoint_sha256"]
                ),
                "original_training_commit": (
                    control["training_commit"]
                ),
            })

        return records, evidence

    finally:

        env.close()


def assess_preflight(frame, settings):

    keys = [
        "training_seed",
        "patient_name",
        "episode_seed",
        "observation_step",
    ]

    if frame.duplicated(
        ["condition"] + keys
    ).any():
        raise RuntimeError("Duplicate preflight records")

    baseline = frame[
        frame["condition"] == "F0"
    ][keys + [
        "observation_sha256",
        "applied_q50",
        "applied_sd",
    ]].rename(columns={
        "observation_sha256": "baseline_observation_sha256",
        "applied_q50": "baseline_median",
        "applied_sd": "baseline_sd",
    })

    paired = frame.merge(
        baseline,
        on=keys,
        how="left",
        validate="many_to_one",
    )

    if paired["baseline_sd"].isna().any():
        raise RuntimeError("Missing paired baseline")

    if not (
        paired["observation_sha256"]
        == paired["baseline_observation_sha256"]
    ).all():
        raise RuntimeError("Nonidentical diagnostic observations")

    if (paired["baseline_sd"] <= 0).any():
        raise RuntimeError("Invalid baseline exploration SD")

    paired["median_difference"] = (
        paired["applied_q50"]
        - paired["baseline_median"]
    )

    paired["sd_ratio"] = (
        paired["applied_sd"]
        / paired["baseline_sd"]
    )

    checks = {
        "same_parameter_count": bool(
            paired["policy_parameters"].nunique() == 1
        ),
        "matched_medians": bool(
            (
                paired["median_difference"].abs()
                <= settings["maximum_median_difference"]
            ).all()
        ),
        "matched_exploration_scale": bool(
            paired["sd_ratio"].between(
                settings["minimum_sd_ratio"],
                settings["maximum_sd_ratio"],
            ).all()
        ),
        "bounded_clipping_probability": bool(
            (
                paired["boundary_probability"]
                <= settings["maximum_boundary_probability"]
            ).all()
        ),
    }

    decision = {
        "checks": checks,
        "passed": all(checks.values()),
    }

    return paired, decision


def preflight(spec, spec_path):

    source = load_json(root / spec["source_spec"])

    controls, _ = audit_training(source)

    controls = {
        record["seed"]: record
        for record in controls
        if record["architecture"] == "LSTM"
    }

    nodes = gaussian_nodes(
        spec["preflight"]["quantile_nodes"]
    )

    records = []
    evidence = {}

    for seed in spec["training_seeds"]:

        path = (
            root / source["config_directory"]
            / f"LSTM_{seed}.json"
        )

        rows, provenance = inspect_policy(
            path,
            "F0",
            spec,
            source,
            nodes,
            control=controls[seed],
        )

        records.extend(rows)
        evidence[f"F0_LSTM_{seed}"] = provenance

    for name, expected in build_configs(spec).items():

        path = (
            root / spec["config_directory"]
            / f"{name}.json"
        )

        if load_json(path) != expected:
            raise RuntimeError(f"Configuration mismatch: {name}")

        condition = name.split("_")[0]

        rows, provenance = inspect_policy(
            path,
            condition,
            spec,
            source,
            nodes,
        )

        records.extend(rows)
        evidence[name] = provenance

    frame = pd.DataFrame(records)

    expected_count = (
        4
        * len(spec["training_seeds"])
        * len(source["training_patients"])
        * len(spec["preflight"]["episode_seeds"])
        * len(spec["preflight"]["observation_steps"])
    )

    if len(frame) != expected_count:
        raise RuntimeError("Incomplete preflight coverage")

    paired, decision = assess_preflight(
        frame,
        spec["preflight"],
    )

    summary = paired.groupby(
        "condition",
        as_index=False,
    ).agg(
        observations=("applied_mean", "size"),
        mean_applied_rate=("applied_mean", "mean"),
        mean_median=("applied_q50", "mean"),
        mean_applied_sd=("applied_sd", "mean"),
        mean_q05=("applied_q05", "mean"),
        mean_q95=("applied_q95", "mean"),
        minimum_sd_ratio=("sd_ratio", "min"),
        maximum_sd_ratio=("sd_ratio", "max"),
        maximum_median_difference=(
            "median_difference",
            lambda values: values.abs().max(),
        ),
        maximum_boundary_probability=(
            "boundary_probability", "max"
        ),
    )

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    output = (
        root / "results/processed/EXP-7F/preflight"
        / run_id
    )

    output.mkdir(parents=True, exist_ok=False)

    paired.to_csv(
        output / "initial_exploration.csv",
        index=False,
    )

    summary.to_csv(
        output / "summary.csv",
        index=False,
    )

    save_json(output / "decision.json", decision)

    save_json(
        output / "provenance.json",
        {
            "experiment_id": "EXP-7F",
            "specification_sha256": sha256(spec_path),
            "training_transitions": 0,
            "diagnostic_simulator_steps": (
                4
                * len(spec["training_seeds"])
                * len(source["training_patients"])
                * len(spec["preflight"]["episode_seeds"])
                * max(spec["preflight"]["observation_steps"])
            ),
            "source_configs": evidence,
            "output_sha256": {
                name: sha256(output / name)
                for name in (
                    "initial_exploration.csv",
                    "summary.csv",
                    "decision.json",
                )
            },
        },
    )

    print("\nINITIAL PHYSICAL EXPLORATION")
    print(summary.to_string(index=False))

    print("\nPREFLIGHT DECISION")
    print(decision)

    print("\nSaved:", output.relative_to(root))

    if not decision["passed"]:
        raise RuntimeError("Initialisation preflight failed")


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)

    args = parser.parse_args()

    path = root / args.config

    preflight(load_json(path), path)


if __name__ == "__main__":
    main()
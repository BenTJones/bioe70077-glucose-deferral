import argparse
import copy
from datetime import datetime, timezone

from simglucose.patient.t1dpatient import T1DPatient

from scripts.train_glucose import (
    root,
    load_json,
    save_json,
    load_experiment,
    sha256,
)

from src.envs.patient_calibration import (
    nominal_basal_from_patient,
    patient_relative_mapping,
)


def build_configs(spec):

    source = load_json(
        root / spec["source_spec"]
    )

    if source["experiment_id"] != "EXP-7D":
        raise ValueError("Incorrect source experiment")

    if spec["training_seeds"] != [7201, 7202, 7203]:
        raise ValueError("Unexpected seed selection")

    if spec["architecture"] != "mlp":
        raise ValueError("Unexpected architecture")

    if spec["action_mode"] != "patient_relative":
        raise ValueError("Unexpected action mode")

    candidates = {}

    for seed in spec["training_seeds"]:

        path = (
            root / source["config_directory"]
            / f"MLP_{seed}.json"
        )

        base, env, _ = load_experiment(path)

        training = base["training"]
        policy = training["policy"]

        if (
            training["seed"] != seed
            or training["total_timesteps"] != 251904
            or training["ppo"]["gae_lambda"] != 0.95
            or policy["architecture"] != "mlp"
            or policy["log_std_init"] != -1.0
            or policy["initial_action_rate"] is not None
        ):
            raise RuntimeError("Unexpected control settings")

        if (
            env["partition"] != "train"
            or env.get("training_patient") is not None
            or env["learned_action_min"] != 0.0
            or env["learned_action_max"] != 0.1
            or env.get("learned_action_curvature", 0.0) != 0.0
            or env.get("learned_action_mode", "absolute") != "absolute"
        ):
            raise RuntimeError("Unexpected control environment")

        name = f"PR_MLP_{seed}"

        config = copy.deepcopy(base)

        config["experiment_id"] = spec["experiment_id"]
        config["run_name"] = name

        config["environment_overrides"][
            "learned_action_mode"
        ] = spec["action_mode"]

        config["output_directory"] = (
            f"{spec['output_directory']}/{name}"
        )

        candidates[name] = config

    return candidates


def audit_patient_settings(env_config):

    manifest = load_json(
        root / env_config["patient_manifest"]
    )

    records = []

    for partition in ("train", "validation"):

        for name in manifest[partition]:

            patient = T1DPatient.withName(
                name,
                random_init_bg=False,
                seed=0,
            )

            basal = nominal_basal_from_patient(patient)

            mapping = patient_relative_mapping(
                basal,
                env_config["learned_action_max"],
            )

            records.append({
                "partition": partition,
                "patient_name": name,
                "nominal_basal": basal,
                "relative_maximum": mapping.maximum,
                "midpoint_rate": mapping.to_rate([0.0]),
            })

    return records


def prepare(spec, spec_path):

    candidates = build_configs(spec)

    directory = root / spec["config_directory"]
    directory.mkdir(parents=True, exist_ok=True)

    for name, config in candidates.items():

        path = directory / f"{name}.json"

        if path.exists() and load_json(path) != config:
            raise RuntimeError(f"Conflicting config: {path}")

    source = load_json(root / spec["source_spec"])

    _, original_env, _ = load_experiment(
        root / source["config_directory"] / "MLP_7201.json"
    )

    settings = audit_patient_settings(original_env)

    config_hashes = {}

    for name, config in candidates.items():

        path = directory / f"{name}.json"

        if not path.exists():
            save_json(path, config)

        load_experiment(path)

        config_hashes[name] = sha256(path)

        print("Verified:", path.relative_to(root))

    print("\nSTATIC PATIENT SETTINGS")

    for row in settings:
        print(row)

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    output = (
        root / "results/processed/EXP-7G/preflight"
        / run_id
    )

    output.mkdir(parents=True, exist_ok=False)

    save_json(
        output / "patient_settings.json",
        {
            "specification_sha256": sha256(spec_path),
            "patient_manifest_sha256": sha256(
                root / original_env["patient_manifest"]
            ),
            "config_sha256": config_hashes,
            "settings": settings,
            "training_transitions": 0,
            "simulator_decisions": 0,
        },
    )

    print("\nConfigurations:", len(candidates))

    print(
        "Total transitions:",
        sum(
            c["training"]["total_timesteps"]
            for c in candidates.values()
        ),
    )

    print("Saved:", output.relative_to(root))


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)

    args = parser.parse_args()
    path = root / args.config

    prepare(load_json(path), path)


if __name__ == "__main__":
    main()
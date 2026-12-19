import argparse
import copy

from scripts.train_glucose import (
    root,
    load_json,
    save_json,
    load_experiment,
    sha256,
)

from scripts.prep_recovery_action_space import (
    build_configs as build_source_configs,
)

from scripts.eval_recovery_population import completed_run


def build_configs(spec):

    if spec["experiment_id"] != "EXP-7H":
        raise ValueError("Incorrect experiment identifier")

    if spec["source_condition"] != "F1":
        raise ValueError("Unexpected source condition")

    if spec["training_seeds"] != [7201, 7202, 7203]:
        raise ValueError("Unexpected training seeds")

    if spec["budget_multiplier"] != 8:
        raise ValueError("Unexpected training budget")

    source = load_json(root / spec["source_spec"])

    if source["experiment_id"] != "EXP-7F":
        raise ValueError("Incorrect source experiment")

    expected_sources = build_source_configs(source)

    candidates = {}
    evidence = {}

    for seed in spec["training_seeds"]:

        source_name = f"F1_LSTM_{seed}"

        source_path = (
            root / source["config_directory"]
            / f"{source_name}.json"
        )

        base, env, env_path = load_experiment(source_path)

        if base != expected_sources[source_name]:
            raise RuntimeError(
                f"Source configuration changed: {source_name}"
            )

        training = base["training"]
        policy = training["policy"]

        if training["total_timesteps"] != 251904:
            raise RuntimeError("Unexpected source budget")

        if training["seed"] != seed:
            raise RuntimeError("Seed mismatch")

        if policy["architecture"] != "lstm_history":
            raise RuntimeError("Unexpected architecture")

        if training["ppo"]["gae_lambda"] != 0.95:
            raise RuntimeError("Unexpected GAE lambda")

        if env["partition"] != "train":
            raise RuntimeError("Incorrect training partition")

        if env["learned_action_max"] != 0.1:
            raise RuntimeError("Unexpected action ceiling")

        if env["learned_action_curvature"] != 4.0:
            raise RuntimeError("Unexpected action curvature")

        if env.get("learned_action_mode", "absolute") != "absolute":
            raise RuntimeError("Unexpected patient calibration")

        if env.get("training_patient") is not None:
            raise RuntimeError("Unexpected patient restriction")

        run = completed_run(
            root / base["output_directory"]
        )

        summary = load_json(run / "summary.json")
        provenance = load_json(run / "provenance.json")

        if summary["actual_timesteps"] != 251904:
            raise RuntimeError("Incomplete historical control")

        if summary["seed"] != seed:
            raise RuntimeError("Historical seed mismatch")

        if load_json(run / "experiment_config.json") != base:
            raise RuntimeError("Historical config mismatch")

        if load_json(run / "environment_config.json") != env:
            raise RuntimeError("Historical environment mismatch")

        expected_hashes = {
            "config_sha256": sha256(source_path),
            "base_environment_sha256": sha256(env_path),
            "patient_manifest_sha256": sha256(
                root / env["patient_manifest"]
            ),
            "scenario_manifest_sha256": sha256(
                root / env["scenario_manifest"]
            ),
        }

        for key, expected in expected_hashes.items():

            if provenance[key] != expected:
                raise RuntimeError(
                    f"Historical provenance mismatch: {key}"
                )

        name = f"F1_LONG_{seed}"

        config = copy.deepcopy(base)

        config["experiment_id"] = spec["experiment_id"]
        config["run_name"] = name

        config["training"]["total_timesteps"] *= (
            spec["budget_multiplier"]
        )

        config["output_directory"] = (
            f"{spec['output_directory']}/{name}"
        )

        budget = config["training"]["total_timesteps"]

        if budget != 2015232:
            raise RuntimeError("Incorrect extended budget")

        if budget % training["ppo"]["n_steps"] != 0:
            raise RuntimeError("Incomplete PPO rollout budget")

        restored = copy.deepcopy(config)

        restored["experiment_id"] = base["experiment_id"]
        restored["run_name"] = base["run_name"]

        restored["output_directory"] = (
            base["output_directory"]
        )

        restored["training"]["total_timesteps"] = (
            base["training"]["total_timesteps"]
        )

        if restored != base:
            raise RuntimeError(
                "Unplanned training configuration changes"
            )

        candidates[name] = config

        evidence[name] = {
            "training_seed": seed,
            "source_config": str(
                source_path.relative_to(root)
            ),
            "source_config_sha256": sha256(source_path),
            "source_run": str(run.relative_to(root)),
            "source_training_commit": provenance["git_commit"],
            "source_checkpoint_sha256": sha256(
                run / "final_model.zip"
            ),
            "source_initial_checkpoint_sha256": sha256(
                run / "initial_model.zip"
            ),
            "source_transitions": summary["actual_timesteps"],
            "extended_transitions": budget,
        }

    return candidates, evidence


def prepare(spec, spec_path):

    candidates, evidence = build_configs(spec)

    directory = root / spec["config_directory"]

    directory.mkdir(parents=True, exist_ok=True)

    for name, config in candidates.items():

        path = directory / f"{name}.json"

        if path.exists() and load_json(path) != config:
            raise RuntimeError(
                f"Conflicting candidate configuration: {path}"
            )

        output = root / config["output_directory"]

        if output.exists() and any(output.iterdir()):
            raise RuntimeError(
                f"Existing training outputs: {output}"
            )

    config_hashes = {}

    for name, config in candidates.items():

        path = directory / f"{name}.json"

        if not path.exists():
            save_json(path, config)

        load_experiment(path)

        config_hashes[name] = sha256(path)

        print("Verified:", path.relative_to(root))

    total = sum(
        c["training"]["total_timesteps"]
        for c in candidates.values()
    )

    record = {
        "experiment_id": spec["experiment_id"],
        "specification_sha256": sha256(spec_path),
        "candidate_config_sha256": config_hashes,
        "historical_controls": evidence,
        "candidate_count": len(candidates),
        "total_training_transitions": total,
    }

    output = (
        root / "results/processed/EXP-7H/preflight"
        / "configuration_audit.json"
    )

    output.parent.mkdir(parents=True, exist_ok=True)

    if output.exists():

        if load_json(output) != record:
            raise RuntimeError("Conflicting preflight evidence")

    else:

        save_json(output, record)

    print("\nEXP-7H CONFIGURATION AUDIT")
    print("Candidates:", len(candidates))
    print("Transitions per policy:", 2015232)
    print("Total training transitions:", total)
    print("Budget multiplier:", spec["budget_multiplier"])
    print("Saved:", output.relative_to(root))


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)

    args = parser.parse_args()
    path = root / args.config

    prepare(load_json(path), path)


if __name__ == "__main__":
    main()
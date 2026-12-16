import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import math
import os
import psutil
import torch
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from src.envs.simglucose_env import GlucoseControlEnv
from src.agents.history_lstm import HistoryLSTMExtractor

root = Path(__file__).resolve().parents[1]

def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )

def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=4, allow_nan=False),
        encoding="utf-8"
    )


def git_command(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=root,
        text=True
    ).strip()

def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

def load_experiment(config_path):
    experiment = load_json(config_path)
    env_path = root / experiment["environment_config"]
    env_config = load_json(env_path)
    env_config.update(
        experiment["environment_overrides"]
    )

    if env_config["partition"] != "train":
        raise ValueError("PPO training requires the training partition")

    if env_config["learned_action_min"] is None:
        raise ValueError("Learned action minimum unresolved")

    if env_config["learned_action_max"] is None:
        raise ValueError("Learned action maximum unresolved")

    training = experiment["training"]
    policy = training["policy"]

    if policy["log_std_init"] is None:
        raise ValueError("Initial exploration unresolved")
    
    if not math.isfinite(float(policy["log_std_init"])):
        raise ValueError("Invalid initial exploration")

    if training["device"] != "cpu":
        raise ValueError("Pilot requires CPU execution")

    if policy["activation"] != "tanh":
        raise ValueError("Unsupported activation")

    build_policy_kwargs(policy)

    if policy.get("architecture", "mlp") == "lstm_history":
        if env_config.get("include_clock", False):
            raise ValueError(
                "LSTM history encoder does not support clock features"
            )

        if policy["lstm"]["history_steps"] != env_config["history_steps"]:
            raise ValueError(
                "LSTM and environment history lengths must match"
            )

    if experiment["validation"]["partition"] != "validation":
        raise ValueError("Invalid validation partition")

    if env_config["reward"] == "negative_risk_terminal":
        if float(env_config["reward_gamma"]) != float(
            experiment["training"]["ppo"]["gamma"]
        ):
            raise ValueError("Reward gamma must match PPO gamma")
    return experiment, env_config, env_path


def build_policy_kwargs(policy):
    architecture = policy.get("architecture", "mlp")

    if architecture not in ("mlp", "lstm_history"):
        raise ValueError(
            f"Unsupported architecture: {architecture}"
        )

    policy_kwargs = {
        "net_arch": {
            "pi": policy["actor_layers"],
            "vf": policy["critic_layers"]
        },
        "activation_fn": torch.nn.Tanh,
        "log_std_init": policy["log_std_init"]
    }

    if architecture == "mlp":
        if "lstm" in policy:
            raise ValueError(
                "LSTM settings supplied for MLP architecture"
            )

        return policy_kwargs

    settings = policy.get("lstm")

    required = {
        "history_steps",
        "hidden_size",
        "n_layers",
    }

    if not isinstance(settings, dict):
        raise ValueError("Missing LSTM settings")

    if set(settings) != required:
        raise ValueError("Invalid LSTM configuration keys")

    for name in required:
        value = settings[name]

        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 1
        ):
            raise ValueError(
                f"Invalid LSTM setting: {name}"
            )

    policy_kwargs.update({
        "features_extractor_class":
            HistoryLSTMExtractor,

        "features_extractor_kwargs":
            dict(settings),

        "share_features_extractor":
            False,
    })

    return policy_kwargs


def build_model(env, training):
    policy = training["policy"]

    policy_kwargs = build_policy_kwargs(policy)

    architecture = policy.get("architecture", "mlp")

    print("Policy architecture:", architecture)

    return PPO(
        "MlpPolicy",
        env,
        seed=training["seed"],
        device=training["device"],
        policy_kwargs=policy_kwargs,
        verbose=1,
        **training["ppo"]
    )


def collect_provenance(
    config_path,
    env_path,
    env_config
):
    packages = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"],
        text=True
    )

    return {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "git_commit": git_command(
            "rev-parse", "HEAD"
        ),

        "git_status": git_command(
            "status", "--short"
        ),

        "config_sha256": sha256(config_path),

        "base_environment_sha256": sha256(env_path),

        "patient_manifest_sha256": sha256(
            root / env_config["patient_manifest"]
        ),

        "scenario_manifest_sha256": sha256(
            root / env_config["scenario_manifest"]
        ),

        "python_version": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "hostname": platform.node(),
        "logical_cpu_count": os.cpu_count(),
        "physical_cpu_count": psutil.cpu_count(logical=False),
        "ram_bytes": int(psutil.virtual_memory().total),
        "execution_device": "cpu",
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),

        "packages": packages.splitlines()
    }

def inspect_initial_policy(model, env, seed):
    observation, _ = env.reset(seed=seed)

    obs_tensor, _ = model.policy.obs_to_tensor(
        observation
    )

    with torch.no_grad():
        distribution = model.policy.get_distribution(
            obs_tensor
        ).distribution

        mean = distribution.mean.cpu().numpy()
        std = distribution.stddev.cpu().numpy()

    action, _ = model.predict(
        observation,
        deterministic=True
    )

    summary = {
        "normalised_mean": float(mean.item()),
        "normalised_std": float(std.item()),
        "deterministic_action": float(
            np.asarray(action).item()
        )
    }

    print("\nInitial policy diagnostics")
    print(json.dumps(summary, indent=4))

    return summary

def main():
    
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True
    )

    args = parser.parse_args()

    config_path = (
        root / args.config
    ).resolve()

    experiment, env_config, env_path = (
        load_experiment(config_path)
    )

    training = experiment["training"]

    torch.set_num_threads(
        training["torch_threads"]
    )

    provenance = collect_provenance(
        config_path,
        env_path,
        env_config
    )

    run_id = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")

    output = (
        root
        / experiment["output_directory"]
        / run_id
    )

    output.mkdir(
        parents=True,
        exist_ok=False
    )

    save_json(
        output / "experiment_config.json",
        experiment
    )

    save_json(
        output / "environment_config.json",
        env_config
    )

    save_json(
        output / "provenance.json",
        provenance
    )

    save_json(
        output / "status.json",
        {"status": "started"}
    )

    env = None
    start = time.perf_counter()

    try:
        diagnostic_env = GlucoseControlEnv(
            env_config
        )

        try:
            check_env(
                diagnostic_env,
                warn=True
            )
        finally:
            diagnostic_env.close()

        env = Monitor(
            GlucoseControlEnv(env_config),
            filename=str(output / "training"),
            info_keywords=(
                "patient_name",
                "episode_seed",
                "horizon_reached"
            )
        )

        model = build_model(env,training)
        rate0 = training["policy"].get("initial_action_rate")
        if rate0 is not None:
            a0 = float(
                env.unwrapped.action_mapping.from_rate(rate0)[0]
            )

            with torch.no_grad():
                model.policy.action_net.bias.fill_(a0)
            print(f"Initial normalised action bias: {a0:.6f}")
        
        initial_diagnostics = inspect_initial_policy(
            model,
            env.unwrapped,
            training["seed"]
        )
        initial_diagnostics["initial_action_rate"] = rate0
        initial_diagnostics["actor_output_bias"] = (model.policy.action_net.bias.detach().cpu().tolist())
        
        save_json(
            output / "initial_policy.json",
            initial_diagnostics
        )

        model.set_logger(
            configure(
                str(output / "logs"),
                ["stdout", "csv"]
            )
        )

        model.save(
            str(output / "initial_model")
        )

        checkpoint_callback = CheckpointCallback(
            save_freq=training["ppo"]["n_steps"] * 10,
            save_path=str(output / "checkpoints"),
            name_prefix="ppo"
        )

        print("Run ID:", run_id)
        print("Training patients:", env.unwrapped.patients)
        print("Requested transitions:",
              training["total_timesteps"])
        print("Output directory:", output)

        train_start = time.perf_counter()

        model.learn(
            total_timesteps=training["total_timesteps"],
            callback=checkpoint_callback,
            log_interval=1
        )

        train_runtime = (time.perf_counter() - train_start)

        model.save(
            str(output / "final_model")
        )

        summary = {
            "run_id": run_id,
            "seed": training["seed"],
            "requested_timesteps": (
                training["total_timesteps"]
            ),
            "actual_timesteps": int(
                model.num_timesteps
            ),
            "training_runtime_seconds": train_runtime,
            "total_runtime_seconds": (
                time.perf_counter() - start
            ),
            "training_steps_per_second": (
                model.num_timesteps / train_runtime
            ),
            "final_checkpoint": "final_model.zip"
        }

        save_json(
            output / "summary.json",
            summary
        )

        save_json(
            output / "status.json",
            {"status": "completed"}
        )

        print("\nTraining summary")
        print(json.dumps(summary, indent=4))

    except BaseException as error:
        save_json(
            output / "status.json",
            {
                "status": "failed_or_interrupted",
                "error_type": type(error).__name__,
                "error": str(error)
            }
        )

        raise

    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
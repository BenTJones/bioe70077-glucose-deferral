import json
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from src.agents.ensemble import (
    PolicyEnsemble,
    EnsembleController,
)
from src.envs.simglucose_env import GlucoseControlEnv
from src.eval.rollout import run_episode

ROOT = Path(__file__).resolve().parents[1]
RUNS = [
    ROOT
    / "results/raw/EXP-0/reward_terminal_A"
    / "20261211T194825882625Z",

    ROOT
    / "results/raw/EXP-0/observation_v1_seed_201"
    / "20261212T132900174889Z",
]

def main():
    torch.set_num_threads(1)
    configs = [
        json.loads(
            (path / "environment_config.json")
            .read_text(encoding="utf-8")
        )
        for path in RUNS
    ]

    for config in configs:
        config.setdefault(
            "insulin_history_scale",
            1.0,
        )

        config.setdefault(
            "include_clock",
            False,
        )

    if configs[0] != configs[1]:
        raise ValueError(
            "Development environment configurations differ"
        )

    config = dict(configs[0])
    config["partition"] = "train"
    config["horizon_minutes"] = 30
    models = [
        PPO.load(
            str(path / "final_model.zip"),
            device="cpu",
        )
        for path in RUNS
    ]

    ensemble = PolicyEnsemble(models)
    controller = EnsembleController(
        ensemble
    )

    env = GlucoseControlEnv(config)

    try:
        observation, _ = env.reset(
            seed=42,
            options={
                "patient_name": "adult#001",
                "episode_seed": 100000,
            },
        )

        prediction = ensemble.predict(
            observation
        )

        member_actions = np.array(
            prediction.member_actions
        )

        np.testing.assert_allclose(
            prediction.mean_action,
            member_actions.mean(),
        )

        np.testing.assert_allclose(
            prediction.disagreement,
            member_actions.std(ddof=1),
        )

        print("Ensemble size:", ensemble.size)
        print("Observation shape:", observation.shape)

        print(
            "Member actions:",
            prediction.member_actions,
        )

        print(
            "Mean action:",
            prediction.mean_action,
        )

        print(
            "Disagreement:",
            prediction.disagreement,
        )

        print(
            "Saturated members:",
            prediction.saturated_members,
        )

        metrics, rows = run_episode(
            env=env,
            controller=controller,
            patient_name="adult#001",
            episode_seed=100000,
            gymnasium_seed=42,
        )

        if len(rows) != 10:
            raise AssertionError(
                "Expected complete 30-minute rollout"
            )

        print("\nRollout metrics:")
        print(json.dumps(metrics, indent=4))

        print("\nFinal ensemble prediction:")
        print(controller.last_prediction)

        print("\nEnsemble smoke test passed")

    finally:
        env.close()

if __name__ == "__main__":
    main()
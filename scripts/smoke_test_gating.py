import json
import torch
from stable_baselines3 import PPO
from scripts.smoke_test_ensemble import RUNS
from src.agents.ensemble import (
    PolicyEnsemble,
    EnsembleController,
)
from src.agents.gated_controller import (
    GatedController,
)
from src.envs.simglucose_env import GlucoseControlEnv
from src.eval.rollout import (
    NativeReferenceController,
    run_episode,
)
from src.gating.gates import (
    ConstantGate,
    DisagreementGate,
    RandomGate,
    ObservableRiskGate,
)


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
            "insulin_history_scale", 1.0
        )
        config.setdefault(
            "include_clock", False
        )

    if configs[0] != configs[1]:
        raise ValueError(
            "Incompatible development configurations"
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

    controllers = {
        "B_ungated": EnsembleController(
            ensemble
        ),
        "C_never": GatedController(
            ensemble,
            ConstantGate(False),
        ),
        "C_always": GatedController(
            ensemble,
            ConstantGate(True),
        ),
        "C_disagreement": GatedController(
            ensemble,
            DisagreementGate(0.05),
        ),
        "D_reference": NativeReferenceController(),
        "F_random": GatedController(
            ensemble,
            RandomGate(0.4, seed=9101),
        ),
        "G_observable_risk": GatedController(
            ensemble,
            ObservableRiskGate(-100.0),
        ),
    }

    env = GlucoseControlEnv(config)

    results = {}
    trajectories = {}

    try:
        for name, controller in controllers.items():
            metrics, rows = run_episode(
                env=env,
                controller=controller,
                patient_name="adult#001",
                episode_seed=100000,
                gymnasium_seed=42,
            )

            results[name] = metrics
            trajectories[name] = rows

            print(f"\n{name}")

            for key in [
                "completed_steps",
                "completion_pct",
                "terminated",
                "deferral_count",
                "deferral_rate_pct",
                "action_changed_count",
                "changed_given_deferral_pct",
                "total_insulin_u",
                "mean_bg",
            ]:
                print(f"{key}: {metrics[key]}")

        physical_fields = [
            "bg",
            "cgm",
            "meal",
            "reward",
            "requested_basal",
            "requested_bolus",
            "applied_insulin_rate",
            "elapsed_minutes",
            "terminated",
            "truncated",
        ]

        def physical_trajectory(name):
            return [
                tuple(
                    row[field]
                    for field in physical_fields
                )
                for row in trajectories[name]
            ]

        if (
            physical_trajectory("B_ungated")
            != physical_trajectory("C_never")
        ):
            raise AssertionError(
                "Never-defer equivalence failed"
            )

        if (
            physical_trajectory("D_reference")
            != physical_trajectory("C_always")
        ):
            raise AssertionError(
                "Always-defer equivalence failed"
            )

        print("\nB = C_never: PASSED")
        print("D = C_always: PASSED")
        print("Gating smoke test passed")

    finally:
        env.close()


if __name__ == "__main__":
    main()
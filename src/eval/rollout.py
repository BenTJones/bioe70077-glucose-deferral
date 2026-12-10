import numpy as np
from simglucose.controller.base import Action
from src.agents.reference_controller import ReferenceController
from src.eval.metrics import compute_episode_metrics

class PPOController:
    def __init__(self, model):
        self.model = model

    def reset(self):
        pass

    def predict(self, observation, env):
        action, _ = self.model.predict(
            observation,
            deterministic=True
        )

        return env.action_mapping.to_native(action)


class RandomController:
    def __init__(self, seed):
        self.seed = int(seed)
        self.rng = None

    def reset(self):
        self.rng = np.random.default_rng(self.seed)

    def predict(self, observation, env):
        action = self.rng.uniform(
            low=-1.0,
            high=1.0,
            size=(1,)
        ).astype(np.float32)

        return env.action_mapping.to_native(action)


class ZeroController:
    def reset(self):
        pass

    def predict(self, observation, env):
        return env.action_mapping.to_native(
            np.array([-1.0], dtype=np.float32)
        )


class NativeReferenceController:
    def __init__(self):
        self.reference = ReferenceController()

    def reset(self):
        self.reference.reset()

    def predict(self, observation, env):
        return self.reference.predict_from_step(
            env.last_step
        )


def run_episode(
    *,
    env,
    controller,
    patient_name,
    episode_seed,
    gymnasium_seed
):
    observation, reset_info = env.reset(
        seed=gymnasium_seed,
        options={
            "patient_name": patient_name,
            "episode_seed": episode_seed
        }
    )

    controller.reset()

    rows = []

    terminated = False
    truncated = False

    while not (terminated or truncated):

        action = controller.predict(
            observation,
            env
        )

        (
            observation,
            reward,
            terminated,
            truncated,
            info
        ) = env.step_native(action)

        rows.append({
            "patient_name": patient_name,
            "episode_seed": int(episode_seed),
            "decision": len(rows) + 1,
            "elapsed_minutes": float(
                info["elapsed_minutes"]
            ),
            "sample_time": float(env.sample_time),
            "pre_action_cgm": float(
                info["pre_action_cgm"]
            ),
            "bg": float(info["bg"]),
            "cgm": float(
                env.last_step.observation.CGM
            ),
            "meal": float(info["meal"]),
            "requested_basal": float(
                info["requested_basal"]
            ),
            "requested_bolus": float(
                info["requested_bolus"]
            ),
            "applied_basal": float(
                info["applied_basal"]
            ),
            "applied_bolus": float(
                info["applied_bolus"]
            ),
            "applied_insulin_rate": float(
                info["applied_insulin_rate"]
            ),
            "reward": float(reward),
            "terminated": bool(terminated),
            "truncated": bool(truncated)
        })

    metrics = compute_episode_metrics(
        bg=[row["bg"] for row in rows],
        rewards=[row["reward"] for row in rows],
        applied_insulin=[
            row["applied_insulin_rate"]
            for row in rows
        ],
        sample_time=env.sample_time,
        horizon_minutes=env.horizon_minutes,
        terminated=terminated,
        truncated=truncated
    )

    metrics.update({
        "patient_name": patient_name,
        "episode_seed": int(episode_seed),
        "gymnasium_seed": int(gymnasium_seed),
        "initial_bg": float(reset_info["bg"]),
        "patient_component_seed": int(
            reset_info["component_seeds"]["patient"]
        ),
        "sensor_component_seed": int(
            reset_info["component_seeds"]["sensor"]
        ),
        "scenario_component_seed": int(
            reset_info["component_seeds"]["scenario"]
        )
    })

    return metrics, rows
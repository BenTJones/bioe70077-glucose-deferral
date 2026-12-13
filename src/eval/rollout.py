import numpy as np
from simglucose.controller.base import Action
from src.agents.reference_controller import ReferenceController
from src.eval.metrics import compute_episode_metrics
import json
from src.agents.ensemble import EnsembleController
from src.agents.gated_controller import GatedController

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

def collect_controller_diagnostics(controller, env):
    diagnostics = {
        "member_actions": None,
        "ensemble_mean_action": None,
        "disagreement": None,
        "saturated_members": None,
        "gate_type": None,
        "gate_score": None,
        "deferred": None,
        "action_changed": None,
        "learned_requested_basal": None,
        "learned_requested_bolus": None,
        "learned_applied_rate": None,
        "reference_requested_basal": None,
        "reference_requested_bolus": None,
    }

    if not isinstance(controller, EnsembleController):
        return diagnostics

    prediction = controller.last_prediction

    if prediction is None:
        raise RuntimeError(
            "Missing ensemble prediction"
        )

    learned_action = env.action_mapping.to_native(
        prediction.as_action()
    )

    learned_applied_rate = (
        float(
            env.sim.pump.basal(
                learned_action.basal
            )
        )
        + float(
            env.sim.pump.bolus(
                learned_action.bolus
            )
        )
    )

    diagnostics.update({
        "member_actions": json.dumps(
            prediction.member_actions
        ),
        "ensemble_mean_action": prediction.mean_action,
        "disagreement": prediction.disagreement,
        "saturated_members": prediction.saturated_members,
        "deferred": False,
        "action_changed": False,
        "learned_requested_basal": float(
            learned_action.basal
        ),
        "learned_requested_bolus": float(
            learned_action.bolus
        ),
        "learned_applied_rate": learned_applied_rate,
    })

    if isinstance(controller, GatedController):
        decision = controller.last_decision

        if decision is None:
            raise RuntimeError(
                "Missing gate decision"
            )

        reference_action = (
            controller.last_reference_action
        )

        diagnostics.update({
            "gate_type": type(
                controller.gate
            ).__name__,
            "gate_score": decision.score,
            "deferred": decision.deferred,
            "reference_requested_basal": float(
                reference_action.basal
            ),
            "reference_requested_bolus": float(
                reference_action.bolus
            ),
        })

    return diagnostics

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

        action = controller.predict(observation,env)

        diagnostics = collect_controller_diagnostics(controller,env,)

        (
            observation,
            reward,
            terminated,
            truncated,
            info
        ) = env.step_native(action)

        if diagnostics["deferred"] is not None:
            different = not np.isclose(
                float(info["applied_insulin_rate"]),
                diagnostics["learned_applied_rate"],
                rtol=0.0,
                atol=1e-12,
            )

            if different and not diagnostics["deferred"]:
                raise RuntimeError(
                    "Ungated action differs from ensemble proposal"
                )

            diagnostics["action_changed"] = bool(
                diagnostics["deferred"] and different
            )

        rows.append({
            **diagnostics,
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
            truncated=truncated,
            deferred=(
                [row["deferred"] for row in rows]
                if rows[0]["deferred"] is not None
                else None
            ),
            action_changed=(
                [row["action_changed"] for row in rows]
                if rows[0]["action_changed"] is not None
                else None
            ),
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

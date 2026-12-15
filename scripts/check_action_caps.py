import json
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from simglucose.controller.base import Action
from src.agents.reference_controller import ReferenceController
from src.envs.simglucose_env import GlucoseControlEnv
from src.eval.rollout import run_episode

root = Path(__file__).resolve().parents[1]


class Variant:
    def __init__(self, mode, cap=0.1):
        self.ref = ReferenceController()
        self.mode = mode
        self.cap = cap

    def reset(self):
        self.ref.reset()

    def predict(self, observation, env):
        a = self.ref.predict_from_step(env.last_step)
        if self.mode == "reference":
            return a
        if self.mode == "no_bolus":
            return Action(basal=a.basal, bolus=0.0)
        total = min(a.basal + a.bolus, self.cap)
        return Action(basal=total, bolus=0.0)


def main():
    config = json.loads(
        (root / "configs/glucose_env_dev.json").read_text(encoding="utf-8")
    )
    if config["partition"] != "train":
        raise ValueError("Diagnostic requires training partition")

    env = GlucoseControlEnv(config)
    rows = []
    try:
        for mode in ["reference", "no_bolus", "cap_0.1"]:
            for patient in env.patients:
                for seed in range(100000, 100005):
                    m, _ = run_episode(
                        env=env,
                        controller=Variant(mode),
                        patient_name=patient,
                        episode_seed=seed,
                        gymnasium_seed=42
                    )
                    rows.append({
                        "mode": mode,
                        "patient": patient,
                        "seed": seed,
                        "tir": m["tir_pct"],
                        "tbr70": m["tbr_70_pct"],
                        "tar180": m["tar_180_pct"],
                        "completion": m["completion_pct"]
                    })
                    print(mode, patient, seed, round(m["tir_pct"], 1))
    finally:
        env.close()

    df = pd.DataFrame(rows)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = root / "results/raw/EXP-0/action_cap_diagnostic" / run_id
    out.mkdir(parents=True, exist_ok=False)
    df.to_csv(out / "episodes.csv", index=False)
    print(df.groupby("mode")[["tir", "tbr70", "tar180", "completion"]].mean())
    print(df.groupby(["mode", "patient"])["tir"].mean().unstack(0))
    print("Saved:", out)


if __name__ == "__main__":
    main()
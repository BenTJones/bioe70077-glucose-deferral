import json
from pathlib import Path

import numpy as np

from src.agents.reference_controller import ReferenceController
from src.envs.simglucose_env import GlucoseControlEnv


root = Path(__file__).resolve().parents[1]


def main():
    config = json.loads(
        (root / "configs/glucose_env_dev.json").read_text(
            encoding="utf-8"
        )
    )

    if config["partition"] != "train":
        raise ValueError("Action audit requires training partition")

    env = GlucoseControlEnv(config)
    reference = ReferenceController()

    basal_rates = []

    try:
        for patient_name in env.patients:
            env.reset(
                seed=42,
                options={
                    "patient_name": patient_name,
                    "episode_seed": 100000
                }
            )

            reference.reset()

            action = reference.predict_from_step(
                env.last_step
            )

            basal = float(action.basal)
            bolus = float(action.bolus)

            if not np.isfinite([basal, bolus]).all():
                raise ValueError("Non-finite reference action")

            if basal <= 0 or bolus != 0:
                raise ValueError("Unexpected reset action")

            basal_rates.append(basal)

            print(
                f"{patient_name}: "
                f"basal={basal:.8f}, "
                f"bolus={bolus:.8f}"
            )

    finally:
        env.close()

    rates = np.asarray(
        basal_rates,
        dtype=np.float64
    )

    print("\nTraining-only summary")
    print("Patients:", len(rates))
    print("Minimum basal:", rates.min())
    print("Maximum basal:", rates.max())
    print("Mean basal:", rates.mean())
    print("Median basal:", np.median(rates))
    print("Inherited pump maximum / median basal:", env.max_basal / np.median(rates))

if __name__ == "__main__":
    main()
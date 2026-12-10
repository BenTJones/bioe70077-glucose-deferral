import csv
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from src.agents.reference_controller import ReferenceController
from src.envs.simglucose_env import GlucoseControlEnv

root = Path(__file__).resolve().parents[1]
def describe(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return None

    return {
        "count": int(values.size),
        "minimum": float(values.min()),
        "median": float(np.median(values)),
        "mean": float(values.mean()),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "maximum": float(values.max())
    }

def main():
    start = time.perf_counter()
    audit_path = root / "configs/exp_0_action_audit.json"
    audit = json.loads(
        audit_path.read_text(encoding="utf-8")
    )
    env_path = root / audit["environment_config"]
    config = json.loads(
        env_path.read_text(encoding="utf-8")
    )

    if config["partition"] != "train":
        raise ValueError("Audit requires training partition")

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    output = root / audit["output_directory"] / run_id
    output.mkdir(parents=True, exist_ok=False)
    env = GlucoseControlEnv(config)
    reference = ReferenceController()
    rows = []
    episodes = []

    try:
        for patient_name in env.patients:
            for episode_seed in audit["episode_seeds"]:

                env.reset(
                    seed=audit["gymnasium_seed"],
                    options={
                        "patient_name": patient_name,
                        "episode_seed": episode_seed
                    }
                )

                reference.reset()

                terminated = False
                truncated = False
                decisions = 0

                while not (terminated or truncated):
                    step = env.last_step
                    action = reference.predict_from_step(
                        step
                    )
                    previous_meal = float(
                        step.info["meal"]
                    )
                    _, reward, terminated, truncated, info = (
                        env.step_native(action)
                    )

                    decisions += 1
                    rows.append({
                        "patient_name": patient_name,
                        "episode_seed": episode_seed,
                        "decision": decisions,
                        "elapsed_minutes": info["elapsed_minutes"],
                        "sample_time": env.sample_time,
                        "pre_action_cgm": info["pre_action_cgm"],
                        "previous_meal": previous_meal,
                        "requested_basal": float(action.basal),
                        "requested_bolus": float(action.bolus),
                        "applied_basal": info["applied_basal"],
                        "applied_bolus": info["applied_bolus"],
                        "applied_insulin_rate": (info["applied_insulin_rate"]),
                        "bg": info["bg"],
                        "reward": reward,
                        "terminated": terminated,
                        "truncated": truncated
                    })

                episodes.append({
                    "patient_name": patient_name,
                    "episode_seed": episode_seed,
                    "decisions": decisions,
                    "elapsed_minutes": env.elapsed_minutes,
                    "terminated": terminated,
                    "truncated": truncated,
                    "horizon_reached": (
                        env.elapsed_minutes >= env.horizon_minutes
                    )
                })

                print(
                    f"{patient_name}, seed={episode_seed}, "
                    f"decisions={decisions}, "
                    f"terminated={terminated}, "
                    f"truncated={truncated}"
                )

    finally:
        env.close()

    for filename, data in [
        ("steps.csv", rows),
        ("episodes.csv", episodes)
    ]:
        with (output / filename).open(
            "w", newline="", encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(data[0].keys())
            )

            writer.writeheader()
            writer.writerows(data)

    basal = np.array([
        row["applied_basal"] for row in rows
    ])

    bolus = np.array([
        row["applied_bolus"] for row in rows
    ])

    total = np.array([
        row["applied_insulin_rate"] for row in rows
    ])

    summary = {
        "run_id": run_id,
        "patients": len(env.patients),
        "episodes": len(episodes),
        "decisions": len(rows),
        "horizon_reached": sum(
            row["horizon_reached"] for row in episodes
        ),
        "physiological_terminations": sum(
            row["terminated"] for row in episodes
        ),
        "positive_bolus_decisions": int(
            np.count_nonzero(bolus > 0)
        ),
        "applied_basal": describe(basal),
        "applied_bolus": describe(bolus),
        "positive_applied_bolus": describe(
            bolus[bolus > 0]
        ),
        "applied_total": describe(total),
        "applied_total_positive_bolus": describe(
            total[bolus > 0]
        ),
        "runtime_seconds": time.perf_counter() - start
    }

    provenance = {
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True
        ).strip(),
        "git_status": subprocess.check_output(
            ["git", "status", "--short"],
            cwd=root,
            text=True
        ).strip(),
        "audit_config_sha256": hashlib.sha256(
            audit_path.read_bytes()
        ).hexdigest(),
        "environment_config_sha256": hashlib.sha256(
            env_path.read_bytes()
        ).hexdigest(),
        "audit_config": audit,
        "environment_config": config
    }

    (output / "summary.json").write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    (output / "provenance.json").write_text(
        json.dumps(provenance, indent=4),
        encoding="utf-8"
    )

    print("\nAudit summary")
    print(json.dumps(summary, indent=4))
    print("\nSaved to:", output)


if __name__ == "__main__":
    main()
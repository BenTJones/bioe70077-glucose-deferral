import argparse
import json
import time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from simglucose.envs import T1DSimGymnaisumEnv

def rollout(config):
    env = T1DSimGymnaisumEnv(
        patient_name = config['patient_name'],
        seed = config['seed'])
    start_time = time.perf_counter()
    obs,info = env.reset(seed = config['seed'])
    sample_time = float(info['sample_time'])
    horizon = config['horizon_minutes']
    if horizon % sample_time != 0:
        raise ValueError(f"Horizon must be a multiple of sample length")
    max_steps = int(horizon / sample_time)
    rows = []
    try:
        for step in range(max_steps):
            action = np.zeros(
                env.action_space.shape,
                dtype = np.float32
            )
            next_obs,reward,terminated,truncated,info = env.step(action)
            horizon_reached = step + 1 == max_steps
            rows.append({
                    "step": step + 1,
                    "time": info["time"].isoformat(),
                    "elapsed_minutes": (step + 1) * sample_time,
                    "patient": info["patient_name"],
                    "cgm_before": float(obs[0]),
                    "cgm_after": float(next_obs[0]),
                    "bg": float(info["bg"]),
                    "meal": float(info["meal"]),
                    "action": float(action[0]),
                    "reward": float(reward),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "horizon_reached": horizon_reached
            })
            
            obs = next_obs
            if terminated or truncated:
                break
            
    finally:
        env.close()
    return pd.DataFrame(rows),time.perf_counter() - start_time
        
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",required=True)
    args = parser.parse_args()
    config = json.loads(
        Path(args.config).read_text('utf-8')
    )
    if config['policy'] != 'zero_action':
        raise ValueError('Policy not supported')
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out = Path(config['output_dir']) / run_id
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8"
    )
    first,runtime1 = rollout(config)
    first.to_csv(out / "rollout1.csv", index=False)
    second,runtime2 = rollout(config)
    second.to_csv(out / "rollout2.csv", index=False)
    check = first.equals(second)
    summary = {
        "patient": config["patient_name"],
        "seed": config["seed"],
        "steps": len(first),
        "elapsed_minutes": float(
            first["elapsed_minutes"].iloc[-1]
        ),
        "terminated": bool(first["terminated"].iloc[-1]),
        "truncated": bool(first["truncated"].iloc[-1]),
        "horizon_reached": bool(
            first["horizon_reached"].iloc[-1]
        ),
        "runtime_seconds_1": runtime1,
        "runtime_seconds_2": runtime2,
        "steps_per_second": len(first) / runtime1,
        "Deterministic_Check": check
    }
        
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )
    
    print(json.dumps(summary, indent=2))
    print(f'Output: {out}')
    assert check, 'Rollouts are not deterministic'
    

if __name__ == "__main__":
    main()
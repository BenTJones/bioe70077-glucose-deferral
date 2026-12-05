import argparse
import hashlib
import json
import time
from pathlib import Path
import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

root = Path(__file__).resolve().parents[1]
def eval_policy(config,model = None):
    env = gym.make(config['environment'])
    rows = []
    try:
        for ep in range(config['evaluation_episodes']):
            seed = config['evaluation_seed_start'] + ep
            obs, _ = env.reset(seed = seed)
            env.action_space.seed(config["random_policy_seed_start"] + ep)
            first_obs = obs.copy()
            ep_return = 0.0
            steps = 0
            while True:
                if model is None:
                    action = env.action_space.sample()
                else:
                    action,_ = model.predict(obs,deterministic = config['deterministic_evaluation'])
                obs, reward, terminated, truncated, _ = env.step(action)
                ep_return += float(reward)
                steps +=1
                if terminated or truncated:
                    break
            rows.append({"episode": ep + 1,
                "evaluation_seed": seed,
                "initial_cos_theta": float(first_obs[0]),
                "initial_sin_theta": float(first_obs[1]),
                "initial_angular_velocity": float(first_obs[2]),
                "episode_return": ep_return,
                "episode_length": steps,
                "terminated": bool(terminated),
                "truncated": bool(truncated)})
            
    finally:
        env.close()
            
    return pd.DataFrame(rows)

def summarise(label,data,runtime):
    returns = data['episode_return'].to_numpy()
    return {
        "policy": label,
        "mean_return": float(np.mean(returns)),
        "episode_sd": float(np.std(returns, ddof=0)),
        "episodes": len(data),
        "evaluation_steps": int(data["episode_length"].sum()),
        "runtime_seconds": runtime
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run_dir = root / args.run_dir
    config = json.loads(
        (run_dir / "config.json").read_text(encoding="utf-8")
    )
    torch.set_num_threads(config["num_threads"])
    output = run_dir / "evaluation"
    output.mkdir(exist_ok=False)
    summaries = []
    ppo_means = []
    print("Evaluating random baseline", flush=True)
    start = time.perf_counter()
    random_results = eval_policy(config)
    runtime = time.perf_counter() - start
    random_results.to_csv(
        output / "random_baseline.csv", index=False
    )
    summaries.append(
        summarise("random", random_results, runtime)
    )
    start_cols = [
        "evaluation_seed",
        "initial_cos_theta",
        "initial_sin_theta",
        "initial_angular_velocity"
    ]
    for seed in config['training_seeds']:
        print(f"Evaluating PPO seed {seed}", flush=True)
        record = json.loads(
            (run_dir / f"seed_{seed}" / "training_summary.json").read_text(encoding="utf-8"))
        if record["status"] != "completed":
            raise RuntimeError(f"Training seed {seed} incomplete")
        
        model_path = root / record["model_path"]
        
        model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if model_hash != record["model_sha256"]:
            raise RuntimeError(f"Model hash mismatch for seed {seed}")
        
        model = PPO.load(model_path,device=config["device"])
        start = time.perf_counter()
        results = eval_policy(config, model)
        runtime = time.perf_counter() - start
        
        if not results[start_cols].equals(random_results[start_cols]):
            raise RuntimeError("Evaluation initial conditions differ")
        
        results["return_difference_vs_random"] = (
            results["episode_return"]- random_results["episode_return"]
        )
        
        results.to_csv(output / f"ppo_seed_{seed}.csv",index=False)
        summary = summarise(f"ppo_{seed}", results, runtime)
        
        summary["mean_difference_vs_random"] = float(
            results["return_difference_vs_random"].mean()
        )
        
        summaries.append(summary)
        ppo_means.append(summary["mean_return"])

        print(json.dumps(summary, indent=2))
        
    pd.DataFrame(summaries).to_csv(output / "policy_summary.csv",index=False)
    
    aggregate =  {
        "independent_training_runs": len(ppo_means),
        "mean_across_training_seeds": float(np.mean(ppo_means)),
        "between_seed_sd": float(np.std(ppo_means, ddof=1)),
        "published_reference_mean": config["reference"]["mean_return"],
        "published_reference_episode_sd": config["reference"]["episode_sd"],
        "mean_difference_vs_reference": float(np.mean(ppo_means)- config["reference"]["mean_return"])
        }
    
    (output / "aggregate_summary.json").write_text(json.dumps(aggregate, indent=2),encoding="utf-8")
    print("\nEXP-R evaluation complete")
    print(pd.DataFrame(summaries).to_string(index=False))
    print(json.dumps(aggregate, indent=2))
    
    
if __name__ == '__main__':
    main()
    
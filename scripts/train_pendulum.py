import argparse
import hashlib
import importlib.metadata as metadata
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from stable_baselines3 import PPO

root = Path(__file__).resolve().parents[1]
def git_out(*args):
    return subprocess.check_output(
        ['git',*args], cwd = root, text = True
    ).strip()
    
def write_json(path,data):
    path.write_text(json.dumps(data,indent=2),encoding='utf-8')
    
def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def train_seed(config,seed,run_dir,checkpoint_dir,common):
    seed_dir = run_dir / f'seed_{seed}'
    seed_dir.mkdir()
    model_dir = checkpoint_dir / f'seed_{seed}'
    model_dir.mkdir()
    
    command = [
        sys.executable,
        "-m", "rl_zoo3.train",
        "--algo", config["algorithm"],
        "--env", config["environment"],
        "--seed", str(seed),
        "-n", str(config["training_timesteps"]),
        "--device", config["device"],
        "--num-threads", str(config["num_threads"]),
        "--vec-env", config["vec_env"],
        "--eval-freq", "-1",
        "--save-freq", "-1",
        "--conf-file", str(root / config["hyperparams_file"]),
        "-f", str(model_dir)
    ]
    
    record = {**common,
        "seed": seed,
        "command": command,
        "requested_timesteps": config["training_timesteps"],
        "status": "running"}
    
    record_path = seed_dir / "training_summary.json"
    write_json(record_path, record)
    print(f'\nTraining Seed:{seed}',flush= True)
    start = time.perf_counter()
    with (seed_dir / 'training_log').open('w',encoding = 'utf-8') as log:
        process = subprocess.Popen(command,
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1)
        
        for l in process.stdout:
            print(l, end='',flush=True)
            log.write(l)
            log.flush()
            
        return_code = process.wait()
        
    record['runtime_secs'] = time.perf_counter() - start
    record['return_code'] = return_code
    if return_code != 0:
        record["status"] = "failed"
        write_json(record_path, record)
        raise RuntimeError(f"Training failed for seed {seed}") 
    
    models = list(
        model_dir.rglob(f'{config["environment"]}.zip')
    )
    if len(models) != 1:
        record["status"] = "model_verification_failed"
        write_json(record_path, record)
        raise RuntimeError(
            f"Expected one final model, found {len(models)}"
        )
        
    model = PPO.load(models[0],device = config['device'])
    record['actual_timesteps'] = model.num_timesteps
    record['model_path'] = models[0].relative_to(root).as_posix()
    record["model_sha256"] = sha256(models[0])
    record['status'] = 'completed'
    write_json(record_path, record)
    print(
        f"Seed {seed} completed: "
        f"{model.num_timesteps} actual steps"
    )
    
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config_path = root / args.config
    config = json.loads(config_path.read_text(encoding="utf-8"))

    if git_out("status", "--porcelain"):
        raise RuntimeError("Commit project changes before training")

    revision = git_out(
        "-C", "scratch/rl-baselines3-zoo",
        "rev-parse", "HEAD"
    )

    if revision != config["zoo_revision"]:
        raise RuntimeError("Unexpected Zoo revision")

    if git_out(
        "-C", "scratch/rl-baselines3-zoo",
        "status", "--porcelain"
    ):
        raise RuntimeError("Upstream Zoo source is modified")

    hyperparams_path = root / config["hyperparams_file"]

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    run_dir = root / config["output_dir"] / run_id
    checkpoint_dir = root / config["checkpoint_dir"] / run_id

    run_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_dir.mkdir(parents=True, exist_ok=False)

    write_json(run_dir / "config.json", config)

    common = {
        "run_id": run_id,
        "git_commit": git_out("rev-parse", "HEAD"),
        "zoo_revision": revision,
        "config_sha256": sha256(config_path),
        "hyperparams_sha256": sha256(hyperparams_path),
        "requirements_sha256": sha256(
            root / "requirements-lock.txt"
        ),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "versions": {
            name: metadata.version(name)
            for name in [
                "stable-baselines3",
                "rl_zoo3",
                "gymnasium",
                "torch",
                "numpy"
            ]
        }
    }
    write_json(run_dir / "metadata.json", common)

    for seed in config["training_seeds"]:
        train_seed(
            config, seed, run_dir, checkpoint_dir, common
        )

    print("\nEXP-R training complete")
    print("Results:", run_dir)


if __name__ == "__main__":
    main()

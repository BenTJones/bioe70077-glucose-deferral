import argparse
import hashlib
import json
import shutil
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def write_json(path, data):
    path.write_text(json.dumps(data, indent=2),encoding="utf-8")
    
def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def archive_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256(source) != sha256(destination):
            raise RuntimeError(f"Archive mismatch: {destination}")
    else:
        shutil.copy2(source, destination)
        
def archive_training(run_dir, config):
    rows = []
    for seed in config["training_seeds"]:
        seed_dir = run_dir / f"seed_{seed}"
        record = read_json(seed_dir / "training_summary.json")
        if record["status"] != "completed":
            raise RuntimeError(f"Incomplete training: {seed}")
        model_path = root/record["model_path"]

        if sha256(model_path) != record["model_sha256"]:
            raise RuntimeError(f"Model hash mismatch: {seed}")
        zoo_dir = model_path.parent
        archive = seed_dir / "zoo_training"
        monitors = sorted(zoo_dir.glob("*.monitor.csv"))
        if len(monitors) != 4:
            raise RuntimeError(f"Expected four monitor files for seed {seed}")

        for monitor in monitors:
            archive_file(monitor, archive / monitor.name)
        for filename in ["config.yml", "args.yml"]:
            source = zoo_dir / config["environment"] / filename
            archive_file(source, archive / filename)
        rows.append({
            "seed": seed,
            "requested_timesteps": record["requested_timesteps"],
            "actual_timesteps": record["actual_timesteps"],
            "runtime_seconds": record["runtime_secs"],
            "training_commit": record["git_commit"],
            "model_sha256": record["model_sha256"]
        })
    training = pd.DataFrame(rows)
    if training["actual_timesteps"].nunique() != 1:
        raise RuntimeError("Unequal training budgets")
    return training

def load_training_eps(run_dir,seed):
    archive = run_dir / f'seed_{seed}' / 'zoo_training'
    frames = []
    for path in sorted(archive.glob('*.monitor.csv')):
        with path.open(encoding = 'utf-8') as f:
            header = json.loads(f.readline().lstrip('#'))
        
        data = pd.read_csv(path,comment='#')
        data["completion_time"] = (data["t"] + header["t_start"])
        data['environment'] = path.stem
        frames.append(data)
    episodes = pd.concat(frames,ignore_index= True)
    episodes = episodes.sort_values('completion_time',kind = 'stable').reset_index(drop = True)
    episodes["completed_episode_steps"] = (episodes["l"].cumsum())
    episodes['rolling_return'] = episodes['r'].rolling(window=100,min_periods=100).mean()
    return episodes

def validate_evaluation(data, config):
    expected = np.arange(
        config["evaluation_seed_start"],
        config["evaluation_seed_start"]+config["evaluation_episodes"])

    if len(data) != config["evaluation_episodes"]:
        raise RuntimeError("Incorrect evaluation episode count")

    if not np.array_equal(data["evaluation_seed"], expected):
        raise RuntimeError("Unexpected evaluation seeds")

    if not np.all(data["episode_length"] == 200):
        raise RuntimeError("Unexpected episode length")

    if not np.isfinite(data["episode_return"]).all():
        raise RuntimeError("Non-finite episode returns")

def analyse_eval(run_dir,config):
    eval = run_dir / 'evaluation'
    datasets = {'random': pd.read_csv(eval / 'random_baseline.csv')}

    for seed in config['training_seeds']:
        datasets[f'ppo_{seed}'] = pd.read_csv(eval / f'ppo_seed_{seed}.csv')
        
    random = datasets['random']
    init_cols = [
        "evaluation_seed",
        "initial_cos_theta",
        "initial_sin_theta",
        "initial_angular_velocity"
    ]
    
    rows = []
    for label,data in datasets.items():
        validate_evaluation(data, config)
        if not data[init_cols].equals(random[init_cols]):
            raise RuntimeError(f'Intial Conditions dont match: {label}')
        returns = data['episode_return'].to_numpy()
        row = {"policy": label,
            "mean_return": float(np.mean(returns)),
            "episode_sd": float(np.std(returns, ddof=0)),
            "episodes": len(data),
            "evaluation_steps": int(data["episode_length"].sum())
            }
        
        if label != 'random':
            diffs = (returns - random['episode_return'].to_numpy())
            np.testing.assert_allclose(
                diffs,
                data['return_difference_vs_random'],
                rtol = 1e-9,
                atol = 1e-8
            )
            row['mean_difference_vs_random'] = float(diffs.mean())
        
        rows.append(row)
            
    summary = pd.DataFrame(rows)
    recorded = pd.read_csv(eval / 'policy_summary.csv').set_index('policy')
    calculated = summary.set_index('policy')
    if set(calculated.index) != set(recorded.index):
        raise RuntimeError("Unexpected policy labels")#
    for column in calculated.columns:
        np.testing.assert_allclose(
            calculated[column],
            recorded.loc[calculated.index, column],
            rtol=1e-9,
            atol=1e-8,
            equal_nan=True
        )
    
    ppo_means = summary.loc[summary['policy'] != 'random', 'mean_return'].to_numpy()
    mean_return = float(np.mean(ppo_means))
    seed_sd = float(np.std(ppo_means, ddof=1))
    reference = config["reference"]["mean_return"]
    random_mean = float(random["episode_return"].mean())
    
    aggregate = {
        "independent_training_runs": len(ppo_means),
        "mean_across_training_seeds": mean_return,
        "between_seed_sd": seed_sd,
        "published_reference_mean": reference,
        "published_reference_episode_sd":config["reference"]["episode_sd"],
        "mean_difference_vs_reference": mean_return - reference,
        "mean_improvement_vs_random": mean_return - random_mean,
        "cost_reduction_vs_random_percent": 100 * (mean_return - random_mean) / abs(random_mean),
        "relative_reference_discrepancy_percent": 100 * abs(mean_return - reference) / abs(reference)
            }    
    
    recorded_agg = read_json(eval / 'aggregate_summary.json')
    for key, value in recorded_agg.items():
        np.testing.assert_allclose(
            aggregate[key],
            value,
            rtol=1e-9,
            atol=1e-8)
        
    print("Evaluation statistics verified against raw CSVs")
    return datasets, summary, aggregate

def save_figure(fig, directory, name):
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(
        directory / f"{name}.png",
        dpi=300,
        bbox_inches="tight")
    plt.close(fig)
    
def plot_training(run_dir, config, directory):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))

    for seed in config["training_seeds"]:
        data = load_training_eps(run_dir, seed)
        data.to_csv(directory / f"training_seed_{seed}.csv",
            index=False)
        ax.plot(
            data["completed_episode_steps"],
            data["rolling_return"],
            label=f"Seed {seed}",
            linewidth=1.5
        )

    ax.set_xlabel("Transitions in completed training episodes")
    ax.set_ylabel("Mean episode return (100 episodes)")
    ax.set_title("PPO learning on Pendulum-v1")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    save_figure(
        fig, directory, "exp_r_learning_curves"
    )


def plot_evaluation(datasets, config, directory):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    labels = ["Random"] + [f"PPO {seed}" for seed in config["training_seeds"]]

    values = [data["episode_return"].to_numpy() for data in datasets.values()]

    ax.boxplot(
        values,
        tick_labels=labels,
        showmeans=True,
        showfliers=True
    )

    ax.axhline(
        config["reference"]["mean_return"],
        linestyle="--",
        color="black",
        linewidth=1,
        label="Zoo reference mean"
    )

    ax.set_ylabel("Undiscounted episode return")
    ax.set_title("Independent policy evaluation")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    save_figure(fig, directory, "exp_r_evaluation_returns")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run_dir = root / args.run_dir
    config = read_json(run_dir / "config.json")
    directory = run_dir / "analysis"
    directory.mkdir(exist_ok=True)
    training = archive_training(run_dir, config)
    datasets, summary, aggregate = analyse_eval(run_dir, config)

    training.to_csv(directory / "training_summary.csv", index=False)

    summary.to_csv(directory / "verified_policy_summary.csv", index=False)

    write_json(directory / "verified_aggregate_summary.json", aggregate)
    plot_training(run_dir, config, directory)
    plot_evaluation(datasets, config, directory)

    print("\nTraining summary:")
    print(training[
        ["seed", "actual_timesteps", "runtime_seconds"]
    ].to_string(index=False))

    print("\nVerified evaluation summary:")
    print(summary.to_string(index=False))

    print("\nAggregate statistics:")
    print(json.dumps(aggregate, indent=2))

    print("\nAnalysis complete:", directory)


if __name__ == "__main__":
    main()
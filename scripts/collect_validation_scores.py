import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

def episode_weights(lengths):
    lengths = np.asarray(lengths)
    if (lengths.ndim != 1 or not lengths.size or not np.isfinite(lengths).all()
            or np.any(lengths <= 0) or np.any(lengths != np.floor(lengths))):
        raise ValueError('Invalid episode lengths')
    return np.concatenate([np.full(int(n), 1.0 / (len(lengths) * n)) for n in lengths])


def candidate_threshold(scores, weights, target_pct):
    scores = np.asarray(scores, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if (scores.ndim != 1 or not scores.size or scores.shape != weights.shape
            or not np.isfinite(scores).all() or not np.isfinite(weights).all()
            or np.any(weights <= 0) or not math.isfinite(float(target_pct))
            or not 0 < target_pct < 100):
        raise ValueError('Invalid calibration inputs')
    weights = weights / weights.sum()
    order = np.argsort(scores, kind='stable')
    cdf = np.cumsum(weights[order])
    cdf[-1] = 1.0
    # Include numerical tolerance for cumulative summation at exact boundaries.
    i = np.searchsorted(cdf, 1.0 - target_pct / 100.0 - 1e-12, side='left')
    threshold = float(scores[order[i]])
    rate = float(100.0 * weights[scores > threshold].sum())
    return threshold, rate


def append_rows(file, writer, rows):
    if not rows:
        raise ValueError('Empty output batch')
    if writer is None:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
    writer.writerows(rows)
    file.flush()
    return writer


def write_status(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def main():
    import torch
    from stable_baselines3 import PPO
    from scripts.train_ensemble import (
        ROOT, MASTER, INDEX, read, digest, rel, stamp, git, load_design, verify, require_clean,
    )
    from src.agents.ensemble import PolicyEnsemble, EnsembleController
    from src.envs.simglucose_env import GlucoseControlEnv
    from src.eval.rollout import run_episode
    from src.gating.gates import observable_risk_score

    class ScoreController(EnsembleController):
        def reset(self):
            super().reset()
            self.records = []

        def predict(self, observation, env):
            record = {
                'observable_risk_score': observable_risk_score(observation),
                'observation_json': json.dumps(np.asarray(observation).tolist(), allow_nan=False),
            }
            action = super().predict(observation, env)
            self.records.append(record)
            return action

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    config_path = (ROOT / args.config).resolve()
    config = read(config_path)
    require_clean()
    master, env_config, jobs = load_design()
    if (config['experiment_id'] != 'EXP-2A' or config['partition'] != 'validation'
            or config['patients'] != ['adult#004', 'adult#005']
            or config['episode_seeds'] != list(range(200000, 200010))
            or config['episode_seeds'] != master['validation']['episode_seeds']
            or config['gymnasium_seed'] != master['validation']['gymnasium_seed']
            or config['target_rates_pct'] != [5, 10, 20]
            or config['primary_target_pct'] != 10
            or config['weighting'] != 'equal_patient_equal_episode_equal_step_within_episode'
            or config['quantile_rule'] != 'weighted_inverse_cdf_strict_greater_than'
            or env_config['partition'] != 'train'):
        raise ValueError('Unexpected validation design')
    if (ROOT / config['checkpoint_index']).resolve() != INDEX.resolve() or not INDEX.is_file():
        raise ValueError('Expected the frozen EXP-1 checkpoint index')
    if not verify():
        raise RuntimeError('EXP-1 verification failed')
    index = read(INDEX)
    if len(jobs) != 25 or len(index['members']) != 25 or master['replicates'] != 5 or master['members'] != 5:
        raise ValueError('Unexpected ensemble design')
    torch.set_num_threads(master['training']['torch_threads'])
    packages = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True).splitlines()
    package_hash = hashlib.sha256(json.dumps(packages, sort_keys=True).encode('utf-8')).hexdigest()
    for member in index['members']:
        if (member['package_list_sha256'] != package_hash
                or member['python_version'] != sys.version
                or member['torch_version'] != torch.__version__):
            raise ValueError('Current software environment differs from training')
    env_config = dict(env_config, partition='validation')
    env = GlucoseControlEnv(env_config)
    run_id = stamp()
    output = ROOT / config['output_directory'] / run_id
    try:
        if set(env.patients) != set(config['patients']) or len(env.patients) != 2:
            raise ValueError('Unexpected validation population')
        output.mkdir(parents=True, exist_ok=False)
        write_status(output / 'config.json', config)
        write_status(output / 'environment_config.json', env_config)
        write_status(output / 'provenance.json', {
            'evaluation_id': run_id, 'evaluation_commit': git('rev-parse', 'HEAD'),
            'git_status': git('status', '--short'), 'config_sha256': digest(config_path),
            'master_sha256': digest(MASTER), 'checkpoint_index_sha256': digest(INDEX),
            'patient_manifest_sha256': master['patient_manifest_sha256'],
            'scenario_manifest_sha256': master['scenario_manifest_sha256'],
            'package_list_sha256': package_hash, 'python_version': sys.version,
            'torch_version': str(torch.__version__), 'torch_threads': torch.get_num_threads(),
        })
        write_status(output / 'status.json', {'status': 'started'})
        started = time.perf_counter()
        candidates = []
        ensemble_summaries = []
        total_episodes = total_decisions = 0
        try:
            with (output / 'episodes.csv').open('x', newline='', encoding='utf-8') as ef, \
                    (output / 'steps.csv').open('x', newline='', encoding='utf-8') as sf:
                ew = sw = None
                for e in range(1, 6):
                    ensemble_id = f'E{e:02d}'
                    members = sorted((r for r in index['members'] if r['ensemble_id'] == ensemble_id), key=lambda r: r['member_id'])
                    if len(members) != 5 or len({r['seed'] for r in members}) != 5:
                        raise ValueError('Invalid ensemble membership')
                    models = []
                    for member in members:
                        path = ROOT / member['checkpoint']
                        if digest(path) != member['checkpoint_sha256']:
                            raise ValueError(f'Checkpoint hash changed: {path}')
                        model = PPO.load(str(path), device='cpu')
                        if model.num_timesteps != master['expected_actual_timesteps'] or model.seed != member['seed']:
                            raise ValueError(f'Loaded checkpoint metadata mismatch: {path}')
                        models.append(model)
                    controller = ScoreController(PolicyEnsemble(models))
                    if (controller.ensemble.observation_space != env.observation_space
                            or controller.ensemble.action_space != env.action_space):
                        raise ValueError('Checkpoint spaces mismatch')
                    scores, risk, lengths, metrics_list = [], [], [], []
                    for patient in config['patients']:
                        for scenario in config['episode_seeds']:
                            metrics, rows = run_episode(env=env, controller=controller, patient_name=patient,
                                                        episode_seed=scenario, gymnasium_seed=config['gymnasium_seed'])
                            if len(rows) != len(controller.records) or len(rows) != metrics['completed_steps'] or not rows:
                                raise ValueError('Score and trajectory alignment mismatch')
                            if metrics['deferral_count'] != 0:
                                raise ValueError('Ungated rollout deferred')
                            for row, record in zip(rows, controller.records):
                                row.update(record, ensemble_id=ensemble_id, controller='B', evaluation_id=run_id)
                                row['decision_time_minutes'] = row['elapsed_minutes'] - row['sample_time']
                                scores.append(float(row['disagreement']))
                                risk.append(float(row['observable_risk_score']))
                            metrics.update(ensemble_id=ensemble_id, controller='B', evaluation_id=run_id)
                            sw = append_rows(sf, sw, rows)
                            ew = append_rows(ef, ew, [metrics])
                            lengths.append(len(rows))
                            metrics_list.append(metrics)
                            total_episodes += 1
                            total_decisions += len(rows)
                            print(ensemble_id, patient, scenario, 'steps:', len(rows),
                                  'TBR70:', round(metrics['tbr_70_pct'], 3), flush=True)
                    if len(lengths) != 20:
                        raise ValueError('Unexpected episode coverage')
                    weights = episode_weights(lengths)
                    if any(not np.isfinite(v) or v < 0 for v in scores):
                        raise ValueError('Invalid disagreement scores')
                    for kind, values in [('disagreement', scores), ('observable_risk', risk)]:
                        for target in config['target_rates_pct']:
                            threshold, rate = candidate_threshold(values, weights, target)
                            candidates.append({'ensemble_id': ensemble_id, 'gate_type': kind,
                                               'target_rate_pct': target, 'threshold': threshold,
                                               'ungated_exceedance_pct': rate, 'episodes': len(lengths),
                                               'decisions': sum(lengths), 'score_min': min(values), 'score_max': max(values)})
                    ensemble_summaries.append({'ensemble_id': ensemble_id, 'episodes': len(lengths),
                        'decisions': sum(lengths), 'terminated': sum(int(m['terminated']) for m in metrics_list),
                        **{k: float(np.mean([m[k] for m in metrics_list])) for k in ('tir_pct', 'tbr_70_pct', 'tbr_54_pct', 'tar_180_pct', 'tar_250_pct', 'completion_pct')}})
                    del controller, models, model
            if total_episodes != 100 or len(candidates) != 30:
                raise ValueError('Unexpected collection totals')
            with (output / 'candidate_thresholds.csv').open('x', newline='', encoding='utf-8') as f:
                append_rows(f, None, candidates)
            with (output / 'ensemble_summary.csv').open('x', newline='', encoding='utf-8') as f:
                append_rows(f, None, ensemble_summaries)
            summary = {'evaluation_id': run_id, 'partition': 'validation', 'ensembles': 5,
                       'patients': 2, 'episodes': total_episodes, 'decisions': total_decisions,
                       'candidates': len(candidates), 'runtime_seconds': time.perf_counter() - started}
            write_status(output / 'summary.json', summary)
            write_status(output / 'status.json', {'status': 'completed'})
            print(json.dumps(summary, indent=2))
            print('Saved:', rel(output))
        except BaseException as error:
            write_status(output / 'status.json', {'status': 'failed_or_interrupted', 'error_type': type(error).__name__, 'error': str(error)})
            raise
    finally:
        env.close()


if __name__ == '__main__':
    main()

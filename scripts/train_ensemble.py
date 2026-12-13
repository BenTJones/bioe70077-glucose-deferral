"""Prepare, launch and audit EXP-1 without changing the PPO trainer."""
import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / 'configs/exp_1_ensemble_training.json'
ENV = ROOT / 'configs/exp_1_environment.json'
MANIFEST = ROOT / 'manifests/ensemble_seeds.json'
SOURCE = ROOT / 'results/raw/EXP-0/reward_terminal_A/20261211T194825882625Z'
RAW = ROOT / 'results/raw/EXP-1'
INDEX = ROOT / 'results/processed/EXP-1/checkpoint_index.json'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, indent=4, allow_nan=False)
        f.write('\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path):
    return path.relative_to(ROOT).as_posix()


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def make_jobs(replicates=5, members=5, first_seed=1001):
    if not all(type(x) is int for x in (replicates, members, first_seed)):
        raise ValueError('Expected integer design parameters')
    if replicates < 1 or members < 2 or first_seed < 0:
        raise ValueError('Invalid ensemble design')
    jobs = []
    for e in range(1, replicates + 1):
        for m in range(1, members + 1):
            name = f'E{e:02d}_M{m:02d}'
            jobs.append({
                'ensemble_id': f'E{e:02d}', 'member_id': f'M{m:02d}',
                'seed': first_seed + (e - 1) * members + m - 1,
                'single_policy_baseline': m == 1,
                'config': f'configs/exp_1_members/{name}.json',
                'output_directory': f'results/raw/EXP-1/{name}',
                'name': name,
            })
    if {101, 201, 301} & {j['seed'] for j in jobs}:
        raise ValueError('Development seed reused')
    return jobs


def member_config(master, job):
    training = copy.deepcopy(master['training'])
    training['seed'] = job['seed']
    return {
        'experiment_id': 'EXP-1', 'run_name': job['name'],
        'environment_config': master['environment_config'],
        'environment_overrides': {},
        'training': training,
        'validation': copy.deepcopy(master['validation']),
        'output_directory': job['output_directory'],
    }


def prepare():
    original = read(SOURCE / 'experiment_config.json')
    env = read(SOURCE / 'environment_config.json')
    provenance = read(SOURCE / 'provenance.json')
    if read(SOURCE / 'status.json')['status'] != 'completed':
        raise ValueError('Development source not completed')
    if original != read(ROOT / 'configs/exp_0_reward_terminal_A.json'):
        raise ValueError('Saved and current Run A experiment configs differ')
    expected_env = read(ROOT / original['environment_config'])
    expected_env.update(original['environment_overrides'])
    if expected_env != env:
        raise ValueError('Current resolved environment differs from saved Run A')
    expected = {'partition': 'train', 'history_steps': 20,
                'horizon_minutes': 1440, 'reward': 'negative_risk_terminal',
                'reward_gamma': 0.99, 'reward_risk_scale': 100.0,
                'learned_action_min': 0.0, 'learned_action_max': 0.1}
    if any(env.get(k) != v for k, v in expected.items()):
        raise ValueError('Unexpected retained environment settings')
    if env.get('include_clock', False) or env.get('insulin_history_scale', 1.0) != 1.0:
        raise ValueError('Expected observation v1')
    training = copy.deepcopy(original['training'])
    if (training.pop('seed') != 101 or training['total_timesteps'] != 250000
            or training['device'] != 'cpu' or training['torch_threads'] != 1
            or training['ppo']['n_steps'] != 2048
            or training['policy'].get('initial_action_rate') is not None):
        raise ValueError('Unexpected retained PPO settings')
    hashes = {}
    for name in ('patient', 'scenario'):
        path = ROOT / env[f'{name}_manifest']
        hashes[name] = digest(path)
        if hashes[name] != provenance[f'{name}_manifest_sha256']:
            raise ValueError(f'{name} manifest changed since development')
    env.update(experiment_id='EXP-1', insulin_history_scale=1.0, include_clock=False)
    jobs = make_jobs()
    paths = [MASTER, ENV, MANIFEST] + [ROOT / j['config'] for j in jobs]
    if any(p.exists() for p in paths):
        raise FileExistsError('EXP-1 configuration already exists; do not overwrite')
    if RAW.exists():
        raise FileExistsError('EXP-1 raw directory already exists')
    master = {
        'experiment_id': 'EXP-1', 'replicates': 5, 'members': 5,
        'first_seed': 1001, 'environment_config': rel(ENV),
        'seed_manifest': rel(MANIFEST), 'training': training,
        'validation': original['validation'],
        'expected_actual_timesteps': 251904,
        'checkpoint_rule': 'final_only', 'default_workers': 2,
        'source_run': rel(SOURCE), 'source_experiment_sha256': digest(SOURCE / 'experiment_config.json'),
        'source_environment_sha256': digest(SOURCE / 'environment_config.json'),
        'patient_manifest_sha256': hashes['patient'], 'scenario_manifest_sha256': hashes['scenario'],
    }
    write_new(ENV, env)
    master['environment_sha256'] = digest(ENV)
    for job in jobs:
        path = ROOT / job['config']
        write_new(path, member_config(master, job))
        job['config_sha256'] = digest(path)
    write_new(MANIFEST, {'jobs': jobs})
    master['seed_manifest_sha256'] = digest(MANIFEST)
    write_new(MASTER, master)
    print(f'Prepared {len(jobs)} independent training configurations')
    print('Master:', rel(MASTER))
    print('Manifest:', rel(MANIFEST))


def load_design():
    master = read(MASTER)
    if master['experiment_id'] != 'EXP-1' or master['checkpoint_rule'] != 'final_only':
        raise ValueError('Invalid experiment or checkpoint rule')
    if digest(MANIFEST) != master['seed_manifest_sha256'] or digest(ENV) != master['environment_sha256']:
        raise ValueError('Frozen manifest or environment changed')
    if master['environment_config'] != rel(ENV) or master['seed_manifest'] != rel(MANIFEST):
        raise ValueError('Unexpected frozen paths')
    env = read(ENV)
    if env['partition'] != 'train' or master['validation']['partition'] != 'validation':
        raise ValueError('Partition violation')
    for name in ('patient', 'scenario'):
        if digest(ROOT / env[f'{name}_manifest']) != master[f'{name}_manifest_sha256']:
            raise ValueError(f'{name} manifest changed')
    jobs = read(MANIFEST)['jobs']
    expected = make_jobs(master['replicates'], master['members'], master['first_seed'])
    if [{k: v for k, v in j.items() if k != 'config_sha256'} for j in jobs] != expected:
        raise ValueError('Unexpected seed assignments')
    training = master['training']
    actual = math.ceil(training['total_timesteps'] / training['ppo']['n_steps']) * training['ppo']['n_steps']
    if actual != master['expected_actual_timesteps']:
        raise ValueError('Inconsistent training budget')
    for job in jobs:
        path = ROOT / job['config']
        if digest(path) != job['config_sha256'] or read(path) != member_config(master, job):
            raise ValueError(f'Member configuration changed: {job["name"]}')
    return master, env, jobs


def completed_run(job, master, env):
    folder = ROOT / job['output_directory']
    attempts = sorted(p for p in folder.iterdir() if p.is_dir()) if folder.exists() else []
    completed = []
    for path in attempts:
        status_path = path / 'status.json'
        if status_path.exists() and read(status_path)['status'] == 'completed':
            completed.append(path)
    if len(completed) > 1:
        raise ValueError(f'Multiple completed attempts: {job["name"]}; no automatic selection')
    if not completed:
        return None, attempts
    path = completed[0]
    summary = read(path / 'summary.json')
    provenance = read(path / 'provenance.json')
    if read(path / 'experiment_config.json') != member_config(master, job) or read(path / 'environment_config.json') != env:
        raise ValueError(f'Saved configuration mismatch: {path}')
    if (summary['seed'] != job['seed'] or summary['run_id'] != path.name
            or summary['requested_timesteps'] != master['training']['total_timesteps']
            or summary['actual_timesteps'] != master['expected_actual_timesteps']
            or summary['final_checkpoint'] != 'final_model.zip'):
        raise ValueError(f'Unexpected training summary: {path}')
    expected_hashes = {'config_sha256': job['config_sha256'],
                       'base_environment_sha256': master['environment_sha256'],
                       'patient_manifest_sha256': master['patient_manifest_sha256'],
                       'scenario_manifest_sha256': master['scenario_manifest_sha256']}
    if any(provenance[k] != v for k, v in expected_hashes.items()):
        raise ValueError(f'Provenance hash mismatch: {path}')
    checkpoint = path / 'final_model.zip'
    initial = path / 'initial_model.zip'
    if not checkpoint.is_file() or not initial.is_file():
        raise ValueError(f'Missing checkpoint: {path}')
    return {
        'ensemble_id': job['ensemble_id'], 'member_id': job['member_id'],
        'seed': job['seed'], 'single_policy_baseline': job['single_policy_baseline'],
        'run_directory': rel(path), 'checkpoint': rel(checkpoint),
        'checkpoint_sha256': digest(checkpoint), 'initial_checkpoint_sha256': digest(initial),
        'training_commit': provenance['git_commit'], 'training_summary': summary,
        'package_list_sha256': hashlib.sha256(json.dumps(provenance['packages'], sort_keys=True).encode('utf-8')).hexdigest(),
        'python_version': provenance['python_version'], 'torch_version': provenance['torch_version'],
    }, attempts


def verify():
    master, env, jobs = load_design()
    records = []
    for job in jobs:
        record, attempts = completed_run(job, master, env)
        print(job['name'], 'completed' if record else 'pending', f'({len(attempts)} attempts)')
        if record:
            records.append(record)
    print(f'Completed: {len(records)}/{len(jobs)}')
    if len(records) != len(jobs):
        return False
    for key in ('checkpoint_sha256', 'initial_checkpoint_sha256'):
        if len({r[key] for r in records}) != len(records):
            raise ValueError(f'Duplicate checkpoint hashes: {key}')
    # Require the same recorded training commit for all successful jobs.
    if len({r['training_commit'] for r in records}) != 1:
        raise ValueError('Training commits differ; audit before accepting the batch')
    for key in ('package_list_sha256', 'python_version', 'torch_version'):
        if len({r[key] for r in records}) != 1:
            raise ValueError(f'Training software differs: {key}')
    index = {'experiment_id': 'EXP-1', 'master_sha256': digest(MASTER),
             'seed_manifest_sha256': digest(MANIFEST), 'members': records,
             'total_actual_timesteps': sum(r['training_summary']['actual_timesteps'] for r in records)}
    if INDEX.exists():
        if read(INDEX) != index:
            raise ValueError('Existing checkpoint index differs; do not overwrite')
    else:
        write_new(INDEX, index)
    print('Checkpoint index:', rel(INDEX))
    print('Total actual transitions:', index['total_actual_timesteps'])
    return True


def require_clean():
    # Raw results and unrelated research notes are not training inputs.
    dirty = git('status', '--porcelain', '--untracked-files=all', '--',
                'scripts', 'src', 'configs', 'manifests', 'tests', 'requirements-lock.txt')
    if dirty:
        raise RuntimeError('Commit training code/configs first:\n' + dirty)


def run(workers, retry_incomplete):
    master, env, jobs = load_design()
    workers = master['default_workers'] if workers is None else workers
    if not 1 <= workers <= 4:
        raise ValueError('Use 1 to 4 workers')
    require_clean()
    commit = git('rev-parse', 'HEAD')
    RAW.mkdir(parents=True, exist_ok=True)
    lock = RAW / 'batch.lock'
    with lock.open('x', encoding='utf-8') as f:
        f.write(str(os.getpid()) + '\n')
    active = []
    try:
        pending = []
        for job in jobs:
            record, attempts = completed_run(job, master, env)
            if record:
                if record['training_commit'] != commit:
                    raise ValueError('Completed member uses another commit; audit before resuming')
                print('Skipping completed:', job['name'])
            elif attempts and not retry_incomplete:
                raise RuntimeError(f'Incomplete prior attempt: {job["name"]}; inspect logs before retrying')
            else:
                pending.append(job)
        batch = RAW / 'launcher' / stamp()
        batch.mkdir(parents=True, exist_ok=False)
        write_new(batch / 'batch.json', {'commit': commit, 'workers': workers,
                  'master_sha256': digest(MASTER), 'pending': [j['name'] for j in pending],
                  'retry_incomplete': retry_incomplete})
        failed = False
        while pending or active:
            while pending and len(active) < workers and not failed:
                require_clean()
                if git('rev-parse', 'HEAD') != commit:
                    raise RuntimeError('HEAD changed during batch')
                job = pending.pop(0)
                log = (batch / (job['name'] + '.log')).open('x', encoding='utf-8')
                try:
                    process = subprocess.Popen([sys.executable, '-u', '-m', 'scripts.train_glucose',
                                                 '--config', job['config']], cwd=ROOT,
                                                stdout=log, stderr=subprocess.STDOUT)
                except BaseException:
                    log.close()
                    raise
                active.append((job, process, log))
                print('Started:', job['name'], 'seed', job['seed'], 'PID', process.pid, flush=True)
            for item in active[:]:
                job, process, log = item
                code = process.poll()
                if code is None:
                    continue
                log.close()
                active.remove(item)
                write_new(batch / (job['name'] + '.exit.json'), {'returncode': code})
                if code != 0:
                    failed = True
                    print('Failed:', job['name'], 'see', rel(batch), flush=True)
                else:
                    require_clean()
                    if git('rev-parse', 'HEAD') != commit:
                        raise RuntimeError('HEAD changed during batch')
                    record, _ = completed_run(job, master, env)
                    if record is None or record['training_commit'] != commit:
                        raise RuntimeError('Process exited without valid completed run')
                    print('Completed:', job['name'], flush=True)
            if failed and not active:
                raise RuntimeError('Batch stopped after a failed job; completed members retained')
            if active:
                time.sleep(2)
        print('Batch finished. Run verify to build the checkpoint index.')
    finally:
        # On interruption, stop remaining workers; their raw attempts are retained.
        for _, process, log in active:
            if process.poll() is None:
                process.terminate()
        for _, process, log in active:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            log.close()
        lock.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'run', 'verify'])
    parser.add_argument('--workers', type=int)
    parser.add_argument('--retry-incomplete', action='store_true')
    args = parser.parse_args()
    if args.command != 'run' and (args.workers is not None or args.retry_incomplete):
        parser.error('Worker and retry flags are only for run')
    if args.command == 'prepare':
        prepare()
    elif args.command == 'run':
        run(args.workers, args.retry_incomplete)
    else:
        if not verify():
            sys.exit(1)


if __name__ == '__main__':
    main()

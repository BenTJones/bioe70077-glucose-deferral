"""EXP-2B: validation-only closed-loop calibration of frozen gates."""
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

from scripts.collect_validation_scores import (
    append_rows, write_status, candidate_threshold, episode_weights,
)

ENSEMBLES = tuple(f'E{i:02d}' for i in range(1, 6))
PATIENTS = ('adult#004', 'adult#005')
SEEDS = tuple(range(200000, 200010))
TARGETS = (5, 10, 20)
KINDS = ('disagreement', 'observable_risk')


def make_candidates(rows):
    """Preserve original thresholds, deduplicate ties, add floor bracket."""
    out = []
    for ensemble in ENSEMBLES:
        for kind in KINDS:
            group = [r for r in rows if r['ensemble_id'] == ensemble and r['gate_type'] == kind]
            if len(group) != 3 or {int(r['target_rate_pct']) for r in group} != set(TARGETS):
                raise ValueError('Invalid candidate coverage')
            unique = {}
            for r in sorted(group, key=lambda r: int(r['target_rate_pct'])):
                threshold = float(r['threshold'])
                exceedance = float(r['ungated_exceedance_pct'])
                if not math.isfinite(threshold) or not 0 <= exceedance <= 100:
                    raise ValueError('Invalid candidate threshold or rate')
                if kind == 'disagreement' and threshold < 0:
                    raise ValueError('Negative disagreement threshold')
                target = int(r['target_rate_pct'])
                if threshold in unique:
                    unique[threshold]['nominal_targets_pct'].append(target)
                else:
                    unique[threshold] = dict(ensemble_id=ensemble, gate_type=kind,
                        candidate_id=f'{kind}_{target:02d}', parameter=threshold,
                        nominal_targets_pct=[target], source='ungated_quantile')
            out.extend(unique.values())
            maximum = float(group[0]['score_max'])
            if kind == 'observable_risk' and any(float(r['threshold']) == maximum and
                    float(r['ungated_exceedance_pct']) == 0 for r in group):
                below = math.nextafter(maximum, -math.inf)
                if below not in unique:
                    out.append(dict(ensemble_id=ensemble, gate_type=kind,
                        candidate_id='observable_risk_max_bracket', parameter=below,
                        nominal_targets_pct=[], source='strict_threshold_tie_bracket'))
        for target in TARGETS:
            out.append(dict(ensemble_id=ensemble, gate_type='random', candidate_id=f'random_{target:02d}',
                parameter=target/100, nominal_targets_pct=[target], source='fixed_probability_grid'))
    if len(rows) != 30:
        raise ValueError('Unexpected original candidate count')
    return out


def gate_seed(base, ensemble, patient, scenario):
    # Common random numbers across probabilities; separate from simulator RNG.
    return int(np.random.SeedSequence([base, int(ensemble[1:]), PATIENTS.index(patient), scenario, 2202]).generate_state(1)[0])


def nearest_rate(candidates, target):
    if not candidates or not math.isfinite(target):
        raise ValueError('Invalid rate selection')
    for r in candidates:
        rate = float(r['deferral_rate_pct'])
        if not math.isfinite(rate) or not 0 <= rate <= 100:
            raise ValueError('Invalid realised rate')
    return min(candidates, key=lambda r: (abs(float(r['deferral_rate_pct'])-target),
                                         float(r['deferral_rate_pct']), r['candidate_id']))


def select_operating_points(summaries, tolerance=2.0):
    """Select on rates alone; no glucose outcomes enter this function."""
    out = []
    for e in ENSEMBLES:
        groups = {kind: [r for r in summaries if r['ensemble_id'] == e and r['gate_type'] == kind]
                  for kind in ('disagreement', 'random', 'observable_risk')}
        for target in TARGETS:
            c = nearest_rate(groups['disagreement'], target)
            c_rate = float(c['deferral_rate_pct'])
            for kind in groups:
                chosen = c if kind == 'disagreement' else nearest_rate(groups[kind], c_rate)
                rate = float(chosen['deferral_rate_pct'])
                out.append(dict(ensemble_id=e, target_rate_pct=target, gate_type=kind,
                    candidate_id=chosen['candidate_id'], parameter=float(chosen['parameter']),
                    validation_rate_pct=rate, disagreement_rate_pct=c_rate,
                    difference_from_disagreement_pp=rate-c_rate,
                    disagreement_target_met=abs(c_rate-target) <= tolerance,
                    rate_match_met=abs(rate-c_rate) <= tolerance))
    return out


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def audit_source(source, read, digest, index_path, master, env_config):
    """Recompute all 30 thresholds from the exact completed ungated source."""
    summary = read(source/'summary.json')
    config = read(source/'config.json')
    provenance = read(source/'provenance.json')
    if (read(source/'status.json')['status'] != 'completed' or
            summary['evaluation_id'] != source.name or summary['partition'] != 'validation' or summary['episodes'] != 100 or
            summary['decisions'] != 48000 or summary['candidates'] != 30 or
            config['partition'] != 'validation' or config['patients'] != list(PATIENTS) or config['episode_seeds'] != list(SEEDS) or
            config['target_rates_pct'] != list(TARGETS) or config['gymnasium_seed'] != 42 or
            read(source/'environment_config.json') != dict(env_config, partition='validation') or
            provenance['checkpoint_index_sha256'] != digest(index_path) or
            any(provenance[k] != master[k] for k in ('patient_manifest_sha256','scenario_manifest_sha256'))):
        raise ValueError('Invalid EXP-2A source or changed model/manifest provenance')
    rows = read_csv(source/'candidate_thresholds.csv')
    steps = read_csv(source/'steps.csv')
    episodes = read_csv(source/'episodes.csv')
    expected = {(e,p,s) for e in ENSEMBLES for p in PATIENTS for s in SEEDS}
    def key(r):
        return r['ensemble_id'], r['patient_name'], int(r['episode_seed'])
    if (len(episodes) != 100 or {key(r) for r in episodes} != expected or
            any(int(r['completed_steps']) != 480 or r['controller'] != 'B' for r in episodes)):
        raise ValueError('Invalid EXP-2A episode coverage')
    grouped = {k: [] for k in expected}
    for r in steps:
        if key(r) not in grouped or r['controller'] != 'B':
            raise ValueError('Invalid EXP-2A step identity')
        grouped[key(r)].append(r)
    if len(steps) != 48000 or any(len(g) != 480 for g in grouped.values()):
        raise ValueError('Invalid EXP-2A step coverage')
    for g in grouped.values():
        if len({int(r['decision']) for r in g}) != 480:
            raise ValueError('Duplicate EXP-2A decisions')
    if len(rows) != 30 or len({(r['ensemble_id'],r['gate_type'],int(r['target_rate_pct'])) for r in rows}) != 30:
        raise ValueError('Invalid threshold table')
    for e in ENSEMBLES:
        groups = [grouped[e,p,s] for p in PATIENTS for s in SEEDS]
        weights = episode_weights([len(g) for g in groups])
        for kind in KINDS:
            column = 'disagreement' if kind == 'disagreement' else 'observable_risk_score'
            scores = np.array([float(r[column]) for g in groups for r in g])
            for r in [r for r in rows if r['ensemble_id']==e and r['gate_type']==kind]:
                threshold, rate = candidate_threshold(scores, weights, int(r['target_rate_pct']))
                if (threshold != float(r['threshold']) or not math.isclose(rate,float(r['ungated_exceedance_pct']),abs_tol=1e-9) or
                    float(scores.min()) != float(r['score_min']) or float(scores.max()) != float(r['score_max'])):
                    raise ValueError('Threshold recomputation mismatch')
    return rows


def main():
    import torch
    from stable_baselines3 import PPO
    from scripts.train_ensemble import ROOT, MASTER, INDEX, read, digest, rel, stamp, git, load_design, verify, require_clean
    from src.agents.ensemble import PolicyEnsemble
    from src.agents.gated_controller import GatedController
    from src.gating.gates import DisagreementGate, ObservableRiskGate, RandomGate, observable_risk_score
    from src.envs.simglucose_env import GlucoseControlEnv
    from src.eval.rollout import run_episode

    class LoggingController(GatedController):
        def reset(self):
            super().reset()
            self.records = []

        def predict(self, observation, env):
            record = {'observable_risk_score': observable_risk_score(observation),
                      'observation_json': json.dumps(np.asarray(observation).tolist(), allow_nan=False)}
            action = super().predict(observation, env)
            self.records.append(record)
            return action

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    config_path = (ROOT/args.config).resolve()
    config = read(config_path)
    if (config['experiment_id'] != 'EXP-2B' or config['partition'] != 'validation' or
            config['patients'] != list(PATIENTS) or config['episode_seeds'] != list(SEEDS) or
            config['gymnasium_seed'] != 42 or config['target_rates_pct'] != list(TARGETS) or
            config['primary_target_pct'] != 10 or config['rate_tolerance_pp'] != 2.0 or
            config['random_gate_base_seed'] != 9101 or config['selection_rule'] != 'nearest_C_to_target_then_F_G_to_C_rate' or
            config['tie_rule'] != 'strict_greater_than_with_maximum_bracket'):
        raise ValueError('Unexpected calibration design')
    require_clean()
    master, env_config, jobs = load_design()
    if not verify():
        raise RuntimeError('EXP-1 verification failed')
    index = read(INDEX)
    if len(jobs)!=25 or len(index['members'])!=25 or master['replicates']!=5 or master['members']!=5:
        raise ValueError('Invalid ensemble design')
    source = ROOT/config['source_run']
    if source.resolve() != (ROOT/'results/raw/EXP-2/score_collection/20261214T133831811935Z').resolve():
        raise ValueError('Unexpected source run')
    original = audit_source(source,read,digest,INDEX,master,env_config)
    candidates = make_candidates(original)
    torch.set_num_threads(master['training']['torch_threads'])
    packages = subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines()
    package_hash = hashlib.sha256(json.dumps(packages,sort_keys=True).encode('utf-8')).hexdigest()
    for r in index['members']:
        if (r['package_list_sha256']!=package_hash or r['python_version']!=sys.version or r['torch_version']!=torch.__version__):
            raise ValueError('Software environment changed')
    env_config = dict(env_config, partition='validation')
    if env_config['horizon_minutes'] != 1440:
        raise ValueError('Unexpected horizon')
    if args.preflight_only:
        print(json.dumps({'preflight': 'passed', 'candidates':len(candidates),
                          'planned_episodes':len(candidates)*20, 'max_decisions':len(candidates)*20*480},indent=2))
        return
    run_id = stamp()
    output = ROOT/config['output_directory']/run_id
    env = GlucoseControlEnv(env_config)
    try:
        if set(env.patients)!=set(PATIENTS):
            raise ValueError('Unexpected validation population')
        output.mkdir(parents=True,exist_ok=False)
        write_status(output/'config.json',config)
        write_status(output/'environment_config.json',env_config)
        write_status(output/'candidates.json',candidates)
        write_status(output/'provenance.json',dict(evaluation_id=run_id,evaluation_commit=git('rev-parse','HEAD'),
            git_status=git('status','--short'),config_sha256=digest(config_path),master_sha256=digest(MASTER),
            checkpoint_index_sha256=digest(INDEX),package_list_sha256=package_hash,python_version=sys.version,
            torch_version=str(torch.__version__),torch_threads=torch.get_num_threads(),
            patient_manifest_sha256=master['patient_manifest_sha256'],scenario_manifest_sha256=master['scenario_manifest_sha256'],
            source_sha256={name:digest(source/name) for name in ('config.json','environment_config.json','status.json','summary.json','provenance.json','steps.csv','episodes.csv','candidate_thresholds.csv')}))
        write_status(output/'status.json',{'status':'started'})
        start = time.perf_counter()
        summaries = []
        n_episodes = n_decisions = 0
        metrics_keys = ('deferral_rate_pct','action_changed_rate_pct','tir_pct','tbr_70_pct','tbr_54_pct','tar_180_pct','tar_250_pct',
                        'completion_pct','tbr_70_lower_pct','tbr_70_upper_pct','tir_lower_pct','tir_upper_pct','total_insulin_u','cumulative_reward')
        try:
            with (output/'episodes.csv').open('x',newline='',encoding='utf-8') as ef, (output/'steps.csv').open('x',newline='',encoding='utf-8') as sf:
                ew=sw=None
                for e in ENSEMBLES:
                    members=sorted((r for r in index['members'] if r['ensemble_id']==e),key=lambda r:r['member_id'])
                    if len(members)!=5 or len({r['seed'] for r in members})!=5:
                        raise ValueError('Invalid member coverage')
                    models=[]
                    for r in members:
                        path=ROOT/r['checkpoint']
                        if digest(path)!=r['checkpoint_sha256']:
                            raise ValueError('Checkpoint changed')
                        model=PPO.load(str(path),device='cpu')
                        if model.seed!=r['seed'] or model.num_timesteps!=master['expected_actual_timesteps']:
                            raise ValueError('Model metadata mismatch')
                        models.append(model)
                    ensemble=PolicyEnsemble(models)
                    for candidate in (r for r in candidates if r['ensemble_id']==e):
                        kind=candidate['gate_type']; parameter=candidate['parameter']; records=[]
                        candidate_start=time.perf_counter()
                        for patient in PATIENTS:
                            for scenario in SEEDS:
                                seed=gate_seed(config['random_gate_base_seed'],e,patient,scenario) if kind=='random' else None
                                gate=(DisagreementGate(parameter) if kind=='disagreement' else
                                      ObservableRiskGate(parameter) if kind=='observable_risk' else RandomGate(parameter,seed))
                                controller=LoggingController(ensemble,gate)
                                metrics,rows=run_episode(env=env,controller=controller,patient_name=patient,
                                    episode_seed=scenario,gymnasium_seed=config['gymnasium_seed'])
                                if len(rows)!=len(controller.records) or len(rows)!=metrics['completed_steps'] or not rows:
                                    raise ValueError('Trajectory alignment error')
                                if sum(int(r['deferred']) for r in rows)!=metrics['deferral_count']:
                                    raise ValueError('Deferral count mismatch')
                                tag=dict(ensemble_id=e,controller={'disagreement':'C','random':'F','observable_risk':'G'}[kind],
                                         candidate_id=candidate['candidate_id'],gate_kind=kind,gate_parameter=parameter,
                                         random_gate_seed=seed,evaluation_id=run_id)
                                for row,record in zip(rows,controller.records):
                                    row.update(record,**tag)
                                    row['decision_time_minutes']=row['elapsed_minutes']-row['sample_time']
                                metrics.update(tag)
                                for k in metrics_keys:
                                    if not math.isfinite(float(metrics[k])):
                                        raise ValueError('Non-finite episode metric: '+k)
                                sw=append_rows(sf,sw,rows); ew=append_rows(ef,ew,[metrics])
                                records.append(metrics); n_episodes+=1; n_decisions+=len(rows)
                        if len(records)!=20 or {(r['patient_name'],r['episode_seed']) for r in records}!={(p,s) for p in PATIENTS for s in SEEDS}:
                            raise ValueError('Incomplete candidate episode coverage')
                        summary=dict(ensemble_id=e,gate_type=kind,candidate_id=candidate['candidate_id'],parameter=parameter,
                            nominal_targets_pct=json.dumps(candidate['nominal_targets_pct']),source=candidate['source'],
                            episodes=len(records),decisions=sum(r['completed_steps'] for r in records),
                            terminated=sum(int(r['terminated']) for r in records),runtime_seconds=time.perf_counter()-candidate_start,
                            **{k:float(np.mean([r[k] for r in records])) for k in metrics_keys})
                        summaries.append(summary)
                        print(e,candidate['candidate_id'],'rate:',round(summary['deferral_rate_pct'],4),'TBR70:',round(summary['tbr_70_pct'],4),flush=True)
                    del controller,ensemble,models,model
            if n_episodes!=len(candidates)*20 or len(summaries)!=len(candidates):
                raise ValueError('Incomplete calibration')
            selection=select_operating_points(summaries,config['rate_tolerance_pp'])
            for name,records in [('candidate_summary.csv',summaries),('operating_points.csv',selection)]:
                with (output/name).open('x',newline='',encoding='utf-8') as f:
                    append_rows(f,None,records)
            write_status(output/'operating_points.json',{'source_run':rel(output),'selection':selection})
            summary=dict(evaluation_id=run_id,partition='validation',candidates=len(candidates),episodes=n_episodes,
                decisions=n_decisions,operating_points=len(selection),runtime_seconds=time.perf_counter()-start)
            write_status(output/'summary.json',summary)
            write_status(output/'status.json',{'status':'completed'})
            print(json.dumps(summary,indent=2)); print('Saved:',rel(output))
        except BaseException as error:
            write_status(output/'status.json',{'status':'failed_or_interrupted','error_type':type(error).__name__,'error':str(error)})
            raise
    finally:
        env.close()


if __name__=='__main__':
    main()

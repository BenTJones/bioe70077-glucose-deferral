"""Frozen EXP-3 evaluation, with independently resumable candidate jobs."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.train_ensemble import (ROOT, MASTER, INDEX, read, rel, stamp, git,
                                    load_design, verify, require_clean, write_new)
from scripts.calibrate_gates import (audit_source, make_candidates, select_operating_points)
from scripts.collect_validation_scores import append_rows, write_status

CONFIG = ROOT/'configs/exp_3_heldout.json'
SOURCE = ROOT/'results/raw/EXP-2/gate_calibration/20261214T145137767591Z'
SCORE_SOURCE = ROOT/'results/raw/EXP-2/score_collection/20261214T133831811935Z'
RAW = ROOT/'results/raw/EXP-3'
EVALUATION_INDEX = ROOT/'results/processed/EXP-3/evaluation_index.json'
ENSEMBLES = tuple(f'E{i:02d}' for i in range(1,6))
COHORTS = {'adult':['adult#003','adult#008'],
           'adolescent':[f'adolescent#{i:03d}' for i in range(1,11)],
           'child':[f'child#{i:03d}' for i in range(1,11)]}
PATIENTS = [p for group in COHORTS.values() for p in group]
SEEDS = list(range(300000,300010))
KIND_SYSTEM = {'disagreement':'C','random':'F','observable_risk':'G'}
SOURCE_FILES = ('config.json','environment_config.json','provenance.json','status.json',
                'summary.json','candidates.json','candidate_summary.csv','operating_points.json',
                'operating_points.csv','episodes.csv','steps.csv')


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def csv_rows(path):
    with path.open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def bool_value(value):
    if value in (True,'True','true','1'):
        return True
    if value in (False,'False','false','0'):
        return False
    raise ValueError('Invalid boolean: '+str(value))


def make_jobs(candidates):
    jobs=[]
    for e in ENSEMBLES:
        for system in ('A','B'):
            jobs.append(dict(job_id=f'{e}_{system}',ensemble_id=e,controller=system,
                             candidate_id=system,gate_kind=None,gate_parameter=None))
        for c in candidates:
            if c['ensemble_id']==e:
                jobs.append(dict(job_id=f'{e}_{c["candidate_id"]}',ensemble_id=e,
                                 controller=KIND_SYSTEM[c['gate_type']],candidate_id=c['candidate_id'],
                                 gate_kind=c['gate_type'],gate_parameter=float(c['parameter'])))
    jobs.append(dict(job_id='D_reference',ensemble_id=None,controller='D',candidate_id='D',
                     gate_kind=None,gate_parameter=None))
    if len(jobs)!=59 or len({j['job_id'] for j in jobs})!=59:
        raise ValueError('Unexpected job design')
    return jobs


def random_seed(e, patient, scenario):
    return int(np.random.SeedSequence([9101,int(e[1:]),PATIENTS.index(patient),scenario,3303]).generate_state(1)[0])


def match_keys(records, patients, seeds):
    keys=[(r['patient_name'],int(r['episode_seed'])) for r in records]
    expected={(p,s) for p in patients for s in seeds}
    if len(keys)!=len(expected) or set(keys)!=expected:
        raise ValueError('Missing or duplicate patient/scenario pairs')


def verify_software(index):
    import torch
    packages=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines()
    package_hash=hashlib.sha256(json.dumps(packages,sort_keys=True).encode('utf-8')).hexdigest()
    for r in index['members']:
        if (r['package_list_sha256']!=package_hash or r['python_version']!=sys.version
                or r['torch_version']!=str(torch.__version__)):
            raise ValueError('Software differs from EXP-1')
    return package_hash


def audit_calibration(master, env):
    summary=read(SOURCE/'summary.json')
    provenance=read(SOURCE/'provenance.json')
    config=read(SOURCE/'config.json')
    if (read(SOURCE/'status.json')['status']!='completed' or
            summary['evaluation_id']!=SOURCE.name or summary['partition']!='validation' or
            [summary[k] for k in ('candidates','episodes','decisions','operating_points')]!=[48,960,460800,45] or
            config['experiment_id']!='EXP-2B' or config['partition']!='validation' or
            config['patients']!=['adult#004','adult#005'] or config['episode_seeds']!=list(range(200000,200010)) or
            config['gymnasium_seed']!=42 or config['rate_tolerance_pp']!=2.0 or
            config['primary_target_pct']!=10 or config['target_rates_pct']!=[5,10,20] or
            config['random_gate_base_seed']!=9101 or config['source_run']!=rel(SCORE_SOURCE) or
            config!=read(ROOT/'configs/exp_2b_gate_calibration.json') or
            provenance['config_sha256']!=digest(ROOT/'configs/exp_2b_gate_calibration.json') or
            read(SOURCE/'environment_config.json')!=dict(env,partition='validation') or
            provenance['checkpoint_index_sha256']!=digest(INDEX) or provenance['master_sha256']!=digest(MASTER) or
            any(provenance[k]!=master[k] for k in ('patient_manifest_sha256','scenario_manifest_sha256'))):
        raise ValueError('Calibration provenance mismatch')
    for name,h in provenance['source_sha256'].items():
        if digest(SCORE_SOURCE/name)!=h:
            raise ValueError('EXP-2A source changed: '+name)
    original=audit_source(SCORE_SOURCE,read,digest,INDEX,master,env)
    candidates=make_candidates(original)
    if len(candidates)!=48 or read(SOURCE/'candidates.json')!=candidates:
        raise ValueError('Calibration candidate grid mismatch')
    groups=defaultdict(list)
    for r in csv_rows(SOURCE/'episodes.csv'):
        groups[(r['ensemble_id'],r['candidate_id'])].append(r)
    summaries=csv_rows(SOURCE/'candidate_summary.csv')
    keys={(c['ensemble_id'],c['candidate_id']) for c in candidates}
    if set(groups)!=keys or len(summaries)!=48 or {(r['ensemble_id'],r['candidate_id']) for r in summaries}!=keys:
        raise ValueError('Calibration coverage mismatch')
    lookup={(r['ensemble_id'],r['candidate_id']):r for r in summaries}
    for c in candidates:
        key=c['ensemble_id'],c['candidate_id']; records=groups[key]; s=lookup[key]
        match_keys(records,['adult#004','adult#005'],range(200000,200010))
        if (s['gate_type']!=c['gate_type'] or float(s['parameter'])!=c['parameter'] or
                int(s['episodes'])!=20 or int(s['decisions'])!=9600 or int(s['terminated'])!=0):
            raise ValueError('Calibration summary mismatch')
        for r in records:
            if (int(r['completed_steps'])!=480 or bool_value(r['terminated']) or not bool_value(r['truncated']) or
                    float(r['missing_minutes'])!=0 or float(r['gate_parameter'])!=c['parameter'] or
                    r['gate_kind']!=c['gate_type'] or r['controller']!=KIND_SYSTEM[c['gate_type']] or
                    not math.isclose(float(r['deferral_rate_pct']),100*int(r['deferral_count'])/480,abs_tol=1e-9) or
                    int(r['action_changed_count'])!=int(r['deferral_count'])):
                raise ValueError('Calibration episode accounting mismatch')
        for field in ('deferral_rate_pct','action_changed_rate_pct','tir_pct','tbr_70_pct','tbr_54_pct',
                      'tar_180_pct','tar_250_pct','completion_pct'):
            if not math.isclose(float(s[field]),float(np.mean([float(r[field]) for r in records])),abs_tol=1e-9):
                raise ValueError('Calibration aggregate mismatch: '+field)
    selected=select_operating_points(summaries,2.0)
    saved=read(SOURCE/'operating_points.json')
    if saved['source_run']!=rel(SOURCE) or saved['selection']!=selected or len(selected)!=45:
        raise ValueError('Rate-only selection recomputation mismatch')
    csv_selection=csv_rows(SOURCE/'operating_points.csv')
    if len(csv_selection)!=45:
        raise ValueError('Operating-point CSV coverage mismatch')
    for row,expected in zip(csv_selection,selected):
        for k,v in expected.items():
            observed=bool_value(row[k]) if isinstance(v,bool) else float(row[k]) if isinstance(v,(int,float)) else row[k]
            if observed!=v: raise ValueError('Operating-point CSV mismatch: '+k)
    return candidates,selected


def build_design():
    master,env,_=load_design()
    if not INDEX.is_file() or not verify():
        raise ValueError('Missing or invalid EXP-1 checkpoint index')
    index=read(INDEX)
    package_hash=verify_software(index)
    manifest=read(ROOT/env['patient_manifest'])
    scenario=read(ROOT/env['scenario_manifest'])
    if manifest['test']!=COHORTS or set(PATIENTS)&(set(manifest['train'])|set(manifest['validation'])):
        raise ValueError('Unexpected held-out population')
    if not all(scenario['test']['seed_start']<=s<scenario['test']['seed_stop_exclusive'] for s in SEEDS):
        raise ValueError('Test scenario bank mismatch')
    if env['partition']!='train' or env['horizon_minutes']!=1440:
        raise ValueError('Frozen environment mismatch')
    candidates,selection=audit_calibration(master,env)
    jobs=make_jobs(candidates)
    return dict(experiment_id='EXP-3',partition='test',cohorts=COHORTS,episode_seeds=SEEDS,
                gymnasium_seed=42,environment_config=dict(env,partition='test'),primary_target_pct=10,
                rate_tolerance_pp=2.0,random_gate_base_seed=9101,random_namespace=3303,
                calibration_source=rel(SOURCE),calibration_sha256={n:digest(SOURCE/n) for n in SOURCE_FILES},
                master_sha256=digest(MASTER),checkpoint_index_sha256=digest(INDEX),
                patient_manifest_sha256=master['patient_manifest_sha256'],scenario_manifest_sha256=master['scenario_manifest_sha256'],
                package_list_sha256=package_hash,operating_points=selection,jobs=jobs,
                planned_episodes=len(jobs)*len(PATIENTS)*len(SEEDS),maximum_decisions=len(jobs)*len(PATIENTS)*len(SEEDS)*480,
                analysis=dict(bootstrap_seed=730077,bootstrap_replicates=10000,scenario_conditioning='fixed_common_bank',
                              matching='piecewise_linear_within_ordered_unique_realised_support',
                              mechanistic_window_decisions=10),default_workers=3)


def require_frozen_repo():
    require_clean()
    if git('status','--porcelain','--','protocol.md',rel(INDEX)):
        raise RuntimeError('Commit protocol and checkpoint index before evaluation')
    if '## EXP-3' not in (ROOT/'protocol.md').read_text(encoding='utf-8'):
        raise RuntimeError('Append and commit the EXP-3 protocol first')


def check_frozen():
    require_frozen_repo()
    config=read(CONFIG)
    if config!=build_design():
        raise ValueError('Frozen design differs from audited inputs')
    return config


def episode_audit(metrics,rows,job,patient,scenario):
    n=len(rows)
    if not 1<=n<=480 or metrics['completed_steps']!=n or metrics['patient_name']!=patient or metrics['episode_seed']!=scenario:
        raise ValueError('Trajectory identity or length mismatch')
    if bool(metrics['terminated'])==bool(metrics['truncated']) or (metrics['truncated'] and n!=480):
        raise ValueError('Invalid ending flags')
    if any(r['patient_name']!=patient or r['episode_seed']!=scenario for r in rows):
        raise ValueError('Step identity mismatch')
    if any(not math.isclose(float(r['elapsed_minutes']),3*(i+1),abs_tol=1e-9) for i,r in enumerate(rows)):
        raise ValueError('Step timing mismatch')
    for name in ('tir_pct','tbr_70_pct','tbr_54_pct','tar_180_pct','tar_250_pct','completion_pct',
                 'tbr_70_lower_pct','tbr_70_upper_pct','tir_lower_pct','tir_upper_pct'):
        if not 0<=float(metrics[name])<=100:
            raise ValueError('Invalid metric: '+name)
    if job['controller'] in ('B','C','F','G'):
        for r in rows:
            if r['deferred'] is None or r['action_changed'] is None or (r['action_changed'] and not r['deferred']):
                raise ValueError('Invalid gate flags')
        for field,count in [('deferred','deferral_count'),('action_changed','action_changed_count')]:
            if sum(int(r[field]) for r in rows)!=metrics[count]:
                raise ValueError('Gate accounting mismatch')
        if job['controller']=='B' and metrics['deferral_count']!=0:
            raise ValueError('Ungated ensemble deferred')
    elif metrics['deferral_count'] is not None:
        raise ValueError('Non-ensemble deferral count must be null')


def execute_job(job, output, config_hash, commit):
    import torch
    from stable_baselines3 import PPO
    from src.envs.heldout_env import HeldOutGlucoseEnv
    from src.agents.ensemble import PolicyEnsemble, EnsembleController
    from src.agents.gated_controller import GatedController
    from src.eval.rollout import PPOController, NativeReferenceController, run_episode
    from src.gating.gates import DisagreementGate, RandomGate, ObservableRiskGate, observable_risk_score

    class LogMixin:
        def reset(self):
            super().reset()
            self.records=[]

        def predict(self,observation,env):
            record=dict(observable_risk_score=observable_risk_score(observation),
                        observation_json=json.dumps(np.asarray(observation).tolist(),allow_nan=False,separators=(',',':')))
            action=super().predict(observation,env)
            self.records.append(record)
            return action

    class LoggedPPO(LogMixin,PPOController):
        pass
    class LoggedEnsemble(LogMixin,EnsembleController):
        pass
    class LoggedGated(LogMixin,GatedController):
        pass
    class LoggedReference(LogMixin,NativeReferenceController):
        pass

    require_frozen_repo()
    if git('rev-parse','HEAD')!=commit or digest(CONFIG)!=config_hash:
        raise ValueError('Frozen execution inputs changed')
    config=read(CONFIG)
    if job not in config['jobs'] or digest(INDEX)!=config['checkpoint_index_sha256']:
        raise ValueError('Unrecognised job or changed checkpoint index')
    for k in ('patient','scenario'):
        if digest(ROOT/config['environment_config'][k+'_manifest'])!=config[k+'_manifest_sha256']:
            raise ValueError('Manifest changed')
    torch.set_num_threads(1)
    env=None
    output.mkdir(parents=True,exist_ok=False)
    write_status(output/'status.json',{'status':'started'})
    start=time.perf_counter()
    try:
        index=read(INDEX)
        members=[r for r in index['members'] if r['ensemble_id']==job['ensemble_id']]
        members.sort(key=lambda r:r['member_id'])
        system=job['controller']
        if system!='D' and len(members)!=5:
            raise ValueError('Invalid ensemble membership')
        if system=='A':
            members=[r for r in members if r['single_policy_baseline']]
            if len(members)!=1:
                raise ValueError('Invalid single-policy assignment')
        models=[]
        for r in members:
            p=ROOT/r['checkpoint']
            if digest(p)!=r['checkpoint_sha256']:
                raise ValueError('Checkpoint changed')
            model=PPO.load(str(p),device='cpu')
            if model.seed!=r['seed'] or model.num_timesteps!=251904:
                raise ValueError('Checkpoint metadata mismatch')
            models.append(model)
        env=HeldOutGlucoseEnv(config['environment_config'])
        if tuple(env.patients)!=tuple(PATIENTS):
            raise ValueError('Held-out environment membership mismatch')
        for model in models:
            if model.observation_space!=env.observation_space or model.action_space!=env.action_space:
                raise ValueError('Policy space mismatch')
        ensemble=PolicyEnsemble(models) if system in ('B','C','F','G') else None
        write_status(output/'provenance.json',dict(job=job,run_id=output.name,evaluation_commit=commit,
            config_sha256=config_hash,checkpoint_index_sha256=config['checkpoint_index_sha256'],
            model_hashes=[r['checkpoint_sha256'] for r in members],package_list_sha256=config['package_list_sha256'],
            python_version=sys.version,torch_version=str(torch.__version__),torch_threads=torch.get_num_threads(),
            platform=platform.platform(),processor=platform.processor(),logical_cpu_count=os.cpu_count(),
            git_status=git('status','--short'),patient_manifest_sha256=config['patient_manifest_sha256'],
            scenario_manifest_sha256=config['scenario_manifest_sha256']))
        records=[]; decisions=0
        with (output/'episodes.csv').open('x',encoding='utf-8',newline='') as ef, gzip.open(output/'steps.csv.gz','wt',encoding='utf-8',newline='',compresslevel=3) as sf:
            ew=sw=None
            for patient in PATIENTS:
                cohort=patient.split('#')[0]
                for scenario in SEEDS:
                    seed=random_seed(job['ensemble_id'],patient,scenario) if system=='F' else None
                    if system=='A': controller=LoggedPPO(models[0])
                    elif system=='B': controller=LoggedEnsemble(ensemble)
                    elif system=='D': controller=LoggedReference()
                    else:
                        p=job['gate_parameter']
                        gate=DisagreementGate(p) if system=='C' else ObservableRiskGate(p) if system=='G' else RandomGate(p,seed)
                        controller=LoggedGated(ensemble,gate)
                    metrics,rows=run_episode(env=env,controller=controller,patient_name=patient,episode_seed=scenario,gymnasium_seed=42)
                    episode_audit(metrics,rows,job,patient,scenario)
                    if len(controller.records)!=len(rows):
                        raise ValueError('Observation alignment mismatch')
                    tag=dict(**job,cohort=cohort,random_gate_seed=seed,evaluation_id=output.name)
                    for row,record in zip(rows,controller.records):
                        row.update(record,**tag)
                        row['decision_time_minutes']=row['elapsed_minutes']-row['sample_time']
                    metrics.update(tag)
                    ew=append_rows(ef,ew,[metrics]); sw=append_rows(sf,sw,rows)
                    records.append(metrics); decisions+=len(rows)
                print(job['job_id'],patient,'completed',flush=True)
        match_keys(records,PATIENTS,SEEDS)
        require_frozen_repo()
        if git('rev-parse','HEAD')!=commit or digest(CONFIG)!=config_hash:
            raise ValueError('Execution inputs changed during job')
        summary=dict(job=job,episodes=len(records),decisions=decisions,terminated=sum(int(r['terminated']) for r in records),
                     runtime_seconds=time.perf_counter()-start,files_sha256={n:digest(output/n) for n in ('episodes.csv','steps.csv.gz','provenance.json')})
        write_status(output/'summary.json',summary)
        write_status(output/'status.json',{'status':'completed'})
    except BaseException as e:
        write_status(output/'status.json',{'status':'failed_or_interrupted','error_type':type(e).__name__,'error':str(e)})
        raise
    finally:
        if env is not None: env.close()


def completed(job,config_hash):
    directory=RAW/job['job_id']
    attempts=sorted(p for p in directory.iterdir() if p.is_dir()) if directory.exists() else []
    good=[p for p in attempts if (p/'status.json').is_file() and read(p/'status.json')['status']=='completed']
    if len(good)>1:
        raise ValueError('Multiple completed attempts: '+job['job_id'])
    if not good: return None,attempts
    p=good[0]; summary=read(p/'summary.json'); provenance=read(p/'provenance.json')
    if summary['job']!=job or provenance['job']!=job or provenance['config_sha256']!=config_hash:
        raise ValueError('Completed job differs from frozen design')
    if set(summary['files_sha256'])!={'episodes.csv','steps.csv.gz','provenance.json'}:
        raise ValueError('Missing output hash')
    config=read(CONFIG)
    expected_members=[r for r in read(INDEX)['members'] if r['ensemble_id']==job['ensemble_id']]
    expected_members.sort(key=lambda r:r['member_id'])
    if job['controller']=='A':
        expected_members=[r for r in expected_members if r['single_policy_baseline']]
    if (provenance['model_hashes']!=[r['checkpoint_sha256'] for r in expected_members] or
            any(provenance[k]!=config[k] for k in ('checkpoint_index_sha256','package_list_sha256',
                                                  'patient_manifest_sha256','scenario_manifest_sha256'))):
        raise ValueError('Completed job provenance differs')
    for n,h in summary['files_sha256'].items():
        if digest(p/n)!=h: raise ValueError('Completed output changed: '+str(p/n))
    records=csv_rows(p/'episodes.csv'); match_keys(records,PATIENTS,SEEDS)
    if (summary['episodes']!=220 or summary['decisions']!=sum(int(r['completed_steps']) for r in records) or
            summary['terminated']!=sum(bool_value(r['terminated']) for r in records)):
        raise ValueError('Completed summary mismatch')
    for r in records:
        n=int(r['completed_steps'])
        if (r['job_id']!=job['job_id'] or r['controller']!=job['controller'] or r['cohort']!=r['patient_name'].split('#')[0]
                or not 1<=n<=480 or bool_value(r['terminated'])==bool_value(r['truncated']) or
                (bool_value(r['truncated']) and n!=480)):
            raise ValueError('Completed episode identity/ending mismatch')
    return dict(job=job,run_directory=rel(p),evaluation_commit=provenance['evaluation_commit'],summary=summary),attempts


def run(config,workers,retry):
    if not 1<=workers<=3: raise ValueError('Use 1–3 workers')
    config_hash=digest(CONFIG); commit=git('rev-parse','HEAD')
    RAW.mkdir(parents=True,exist_ok=True)
    lock=RAW/'batch.lock'
    with lock.open('x',encoding='utf-8') as f: f.write(str(os.getpid())+'\n')
    active=[]
    try:
        pending=[]
        for job in config['jobs']:
            record,attempts=completed(job,config_hash)
            if record:
                if record['evaluation_commit']!=commit: raise ValueError('Completed job uses another commit; audit before resume')
                print('Skipping:',job['job_id'],flush=True)
            elif attempts and not retry: raise RuntimeError('Inspect incomplete attempt first: '+job['job_id'])
            else: pending.append(job)
        batch=RAW/'launcher'/stamp(); batch.mkdir(parents=True,exist_ok=False)
        write_new(batch/'batch.json',dict(commit=commit,config_sha256=config_hash,workers=workers,pending=[j['job_id'] for j in pending]))
        failed=False
        while pending or active:
            while pending and len(active)<workers and not failed:
                require_frozen_repo()
                if git('rev-parse','HEAD')!=commit: raise ValueError('HEAD changed during batch')
                job=pending.pop(0); path=RAW/job['job_id']/stamp()
                log=(batch/(job['job_id']+'.log')).open('x',encoding='utf-8')
                try:
                    proc=subprocess.Popen([sys.executable,'-u','-m','scripts.evaluate_heldout','worker',
                        '--job',job['job_id'],'--attempt',rel(path),'--commit',commit,'--config-hash',config_hash],
                        cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                except BaseException:
                    log.close(); raise
                active.append((job,proc,log)); print('Started:',job['job_id'],proc.pid,flush=True)
            for item in active[:]:
                job,proc,log=item; code=proc.poll()
                if code is None: continue
                active.remove(item); log.close()
                write_new(batch/(job['job_id']+'.exit.json'),{'returncode':code})
                if code!=0:
                    failed=True; print('Failed:',job['job_id'],'see',rel(batch),flush=True)
                else:
                    record,_=completed(job,config_hash)
                    if not record or record['evaluation_commit']!=commit: raise ValueError('Missing verified output')
                    print('Completed:',job['job_id'],flush=True)
            if failed and not active: raise RuntimeError('Batch stopped; completed jobs retained')
            if active: time.sleep(2)
        print('Batch completed. Run verify.')
    finally:
        for _,proc,log in active:
            if proc.poll() is None: proc.terminate()
        for _,proc,log in active:
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
            log.close()
        lock.unlink()


def verify_results(config):
    records=[]
    for job in config['jobs']:
        record,attempts=completed(job,digest(CONFIG))
        print(job['job_id'],'completed' if record else 'pending',f'({len(attempts)} attempts)')
        if record: records.append(record)
    if len(records)!=len(config['jobs']): raise ValueError('Incomplete held-out grid')
    if len({r['evaluation_commit'] for r in records})!=1: raise ValueError('Evaluation commits differ')
    result=dict(experiment_id='EXP-3',config_sha256=digest(CONFIG),jobs=records,
                episodes=sum(r['summary']['episodes'] for r in records),decisions=sum(r['summary']['decisions'] for r in records),
                terminated=sum(r['summary']['terminated'] for r in records),worker_runtime_seconds=sum(r['summary']['runtime_seconds'] for r in records))
    if result['episodes']!=config['planned_episodes']: raise ValueError('Incomplete episode count')
    if EVALUATION_INDEX.exists():
        if read(EVALUATION_INDEX)!=result: raise ValueError('Existing evaluation index differs')
    else: write_new(EVALUATION_INDEX,result)
    print(json.dumps({k:v for k,v in result.items() if k!='jobs'},indent=2)); print('Index:',rel(EVALUATION_INDEX))


def smoke(config):
    import torch
    from stable_baselines3 import PPO
    from src.envs.simglucose_env import GlucoseControlEnv
    from src.agents.ensemble import PolicyEnsemble, EnsembleController
    from src.agents.gated_controller import GatedController
    from src.eval.rollout import NativeReferenceController, run_episode
    from src.gating.gates import ConstantGate
    torch.set_num_threads(1)
    members=sorted([r for r in read(INDEX)['members'] if r['ensemble_id']=='E01'],key=lambda r:r['member_id'])
    models=[]
    for r in members:
        p=ROOT/r['checkpoint']
        if digest(p)!=r['checkpoint_sha256']: raise ValueError('Checkpoint changed')
        models.append(PPO.load(str(p),device='cpu'))
    ensemble=PolicyEnsemble(models)
    env=GlucoseControlEnv(dict(config['environment_config'],partition='validation'))
    output=ROOT/'results/raw/EXP-2/heldout_interface_smoke'/stamp()
    output.mkdir(parents=True,exist_ok=False)
    write_status(output/'status.json',{'status':'started'})
    records=[]; start=time.perf_counter()
    fields=('patient_name','episode_seed','decision','elapsed_minutes','sample_time','pre_action_cgm',
            'bg','cgm','meal','requested_basal','requested_bolus','applied_basal','applied_bolus',
            'applied_insulin_rate','reward','terminated','truncated')
    try:
        for patient in ('adult#004','adult#005'):
            trajectories={}
            for label,controller in [('B',EnsembleController(ensemble)),('never',GatedController(ensemble,ConstantGate(False))),
                                     ('D',NativeReferenceController()),('always',GatedController(ensemble,ConstantGate(True)))]:
                metrics,rows=run_episode(env=env,controller=controller,patient_name=patient,episode_seed=200000,gymnasium_seed=42)
                trajectories[label]=[tuple(r[k] for k in fields) for r in rows]
                if label in ('B','never') and metrics['deferral_count']!=0: raise ValueError('Unexpected deferral')
                if label=='always' and metrics['deferral_count']!=len(rows): raise ValueError('Missing deferral')
                records.append(dict(controller=label,**metrics))
            if trajectories['B']!=trajectories['never'] or trajectories['D']!=trajectories['always']:
                raise ValueError('Full-day equivalence failed: '+patient)
            print(patient,'B=never and D=always PASSED',flush=True)
        with (output/'episodes.csv').open('x',encoding='utf-8',newline='') as f: append_rows(f,None,records)
        write_status(output/'summary.json',dict(evaluation_commit=git('rev-parse','HEAD'),config_sha256=digest(CONFIG),
            partition='validation',episodes=len(records),decisions=sum(r['completed_steps'] for r in records),
            runtime_seconds=time.perf_counter()-start,equivalence_passed=True))
        write_status(output/'status.json',{'status':'completed'})
        print('Validation-only smoke test passed:',rel(output))
    except BaseException as e:
        write_status(output/'status.json',{'status':'failed_or_interrupted','error':str(e)})
        raise
    finally:
        env.close()


def require_smoke():
    folder=ROOT/'results/raw/EXP-2/heldout_interface_smoke'
    for p in sorted(folder.glob('*/summary.json')):
        s=read(p)
        if (read(p.parent/'status.json')['status']=='completed' and s['equivalence_passed'] is True
                and s['evaluation_commit']==git('rev-parse','HEAD') and s['config_sha256']==digest(CONFIG)):
            return
    raise RuntimeError('Run the validation-only full-day smoke test at this commit first')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['prepare','preflight','smoke','run','verify','worker'])
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--retry-incomplete',action='store_true')
    for name in ('job','attempt','commit','config-hash'): parser.add_argument('--'+name)
    args=parser.parse_args()
    if args.command=='worker':
        if not (RAW/'batch.lock').is_file() or not all((args.job,args.attempt,args.commit,args.config_hash)):
            raise RuntimeError('Worker must be started by batch runner')
        config=read(CONFIG); jobs=[j for j in config['jobs'] if j['job_id']==args.job]
        path=(ROOT/args.attempt).resolve()
        if len(jobs)!=1 or path.parent!=(RAW/args.job).resolve(): raise ValueError('Unexpected job path')
        execute_job(jobs[0],path,args.config_hash,args.commit); return
    if args.command=='prepare':
        if CONFIG.exists(): raise FileExistsError('Frozen design already exists; do not overwrite')
        config=build_design(); write_new(CONFIG,config)
    else:
        config=check_frozen()
    if args.command in ('prepare','preflight'):
        print(json.dumps(dict(phase=args.command,jobs=len(config['jobs']),episodes=config['planned_episodes'],
                              maximum_decisions=config['maximum_decisions'],partition=config['partition']),indent=2))
    elif args.command=='smoke': smoke(config)
    elif args.command=='run':
        require_smoke()
        run(config,args.workers,args.retry_incomplete)
    elif args.command=='verify': verify_results(config)


if __name__=='__main__': main()

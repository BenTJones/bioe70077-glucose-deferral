# Research log

**Module:** BIOE70077, Reinforcement Learning for Bioengineers (Imperial College London)
**Working title:** Does Policy Disagreement Improve Intervention Allocation Under Population Shift? A Virtual-Patient Study of RL for Glucose Control.
**Last updated:** 2026-12-07
**Status:** EXP-R (Pendulum benchmark reproduction) is scientifically complete; only the archival tasks in section 5.8 remain. EXP-0 (glucose-control implementation) is in progress: simulator audit and patient partition are done, the environment adapter and PPO pilot are pending.

## 1. Scope and conventions

**Coursework task:** For a fixed PPO ensemble, does disagreement-guided deferral to the same reference controller reduce simulated hypoglycaemia relative to ungated control and random deferral at comparable realised intervention rates on unseen virtual patient cohorts?

The candidate contribution is a controlled investigation of intervention allocation under population shift, not a new PPO optimisation algorithm. Disagreement is a proxy, not calibrated epistemic uncertainty. All glucose experiments are simulation-only; no clinical safety or treatment claims are made.

- `[PENDING]`: work or decision not completed. `[VERIFY]`: evidence or claim requiring confirmation.
- This is a consolidated record; Git retains earlier revisions. Failed runs, negative results, deviations and original raw outputs are preserved.
- `protocol.md` and committed experiment configurations define experimental methods; this log records execution, findings and decisions. Proposed main-study settings (section 6) are not a frozen protocol.
- Every reported result must be traceable to a logged run, with configuration, seed, code revision, dependencies, hardware, runtime and raw evidence.

## 2. Experiment register

| ID | Purpose | Status |
|---|---|---|
| EXP-R | Documented Zoo Pendulum PPO reproduction | Complete. Remaining: checkpoint links, final source citations, final analysis commit |
| EXP-0 | Simulator verification and glucose PPO pilot | Installation, API/source audit, smoke tests and patient partition passed; adapter and pilot pending |
| EXP-1 | Independent PPO ensemble training | Pending |
| EXP-2 | Adult validation and gate calibration | Pending |
| EXP-3 | Held-out adult and shifted-cohort evaluation | Pending |
| EXP-4 | Realised-rate comparison | Pending |
| EXP-5 | Disagreement and failure-mechanism analysis | Pending |
| EXP-6 | Robustness and sensitivity analysis | Pending |

## 3. Software, hardware and provenance (30 November to 5 December)

### 3.1 Repository and commits

Repository: `https://github.com/BenTJones/bioe70077-glucose-deferral`, branch `main`.

| Commit | Recorded milestone |
|---|---|
| `349ad53` | Initial repository; push confirmed |
| `a193407` | PPO environment and trajectory verification; push confirmed |
| `a695137` | Post-Zoo regression and dependency checkpoint; push confirmed |
| `196ecea4a659e0ac6bcec19750df14de404ad832` | EXP-R training implementation |
| `e378ed6` | EXP-R evaluation correction |
| `200757a` | EXP-R evaluation results |
| `[PENDING]` | EXP-R final analysis commit |
| `[PENDING]` | Patient partition implementation commit |
| `[VERIFY]` | Smoke-test execution commits |

Inherited packages and the upstream Zoo clone are kept separate from project-specific code. `.venv/`, `scratch/`, large checkpoints and the coursework paper are excluded from Git. Review logs for personal paths before public release; preserve original records privately if redaction is required.

### 3.2 Hardware and verified software stack

| Item | Value |
|---|---|
| CPU | Intel Core i7-13700H (13th generation) |
| Logical processors | 20 |
| Physical memory | 16,109 MB |
| Platform string | Windows-10-10.0.26200-SP0 |
| Device | CPU |
| Python | 3.11.9 |
| pip | 26.3 |
| setuptools | 65.5.0 |
| SimGlucose | 0.2.11 |
| Gym / Gymnasium | 0.9.4 / 0.29.1 |
| Stable-Baselines3 / SB3-Contrib | 2.3.2 / 2.3.0 |
| RL Baselines3 Zoo | 2.3.0 |
| PyTorch | 2.3.1+cpu |
| NumPy / pandas | 1.26.4 / 2.2.3 |
| SciPy / matplotlib | 1.17.1 / 3.11.2 |
| python-dateutil | 2.9.0.post0 |
| EXP-R PyTorch threads | 2 |

`requirements-lock.txt` holds the complete dependency snapshot, exported with `python -m pip freeze --all`. `pip check` passed. Clean reinstall from the lock is `[PENDING]`. `nvidia-smi` was unavailable, so GPU availability was not established. CPU-only PyTorch reported CUDA unavailable and 14 default threads in its initial diagnostic, distinct from the two-thread EXP-R setting. Glucose-training thread count is `[PENDING]`.

### 3.3 Dependency history and deviations

| Date | Issue or decision | Outcome |
|---|---|---|
| 30 Nov | Python 3.12.7 import failed with `ModuleNotFoundError: No module named 'distutils'` in the legacy dependency stack | Recreated `.venv` with Python 3.11.9; import and dependency checks passed |
| 30 Nov | Precautionary NumPy and pandas pins | Retained; compatibility without pins not tested |
| 5 Dec | SB3 dry-run proposed torch 2.15.0 and setuptools 84.2.1 | Installed torch 2.3.1 CPU and SB3 2.3.2 instead, preserving setuptools 65.5.0 |
| 5 Dec | Zoo dry-run failed: `typepy[datetime]` required dateutil >=2.8,<3, conflicting with the 4.0.0 constraint | Changed only the dateutil constraint to 2.9.0.post0; installation, imports, dependency checks and simulator regression passed |

Preserved snapshots: `requirements-simglucose-lock.txt`, `requirements-pre-zoo-lock.txt` (verify pre-Zoo contents), `constraints-rl.txt`, `constraints-zoo.txt`. PyTorch CPU wheels were installed from `https://download.pytorch.org/whl/cpu`; document this index in the installation instructions.

### 3.4 Inherited source and licences

| Component | Experimental version / revision | Licence evidence |
|---|---|---|
| SimGlucose | `a6f6777586c860457a2a1e6cce6d0bd3fd33d1cc` | MIT, Jinyu Xie (2017) |
| Zoo | v2.3.0, `e06914e9835b8f3233b18d59943b1464b89ddb90` | MIT, Antonin Raffin (2019); exact release evidence `[VERIFY]` |
| SB3 | 2.3.2 | MIT, Antonin Raffin (2019); exact release evidence `[VERIFY]` |
| Gymnasium | 0.29.1 | MIT, OpenAI (2016), Farama Foundation (2022); exact release evidence `[VERIFY]` |

Upstream HEADs inspected on 30 November (not experimental pins): SB3 `95a40163c78037363c0390263869236a85814dc8`, Zoo `d802099afb5ad62f75a0336e922416316162c07c`, Gymnasium `69eae3b0f292bf3f2f4da7771c52c82ed5a5c8cd`.

Licence copies are in `licences/`; attribution is in `NOTICE_third_party.md`. Parameter CSV provenance and redistribution terms remain `[PENDING]`; do not redistribute them separately until resolved. Audit evidence: `scripts/audit_simglucose.py`, `scripts/audit_simglucose_api.py`, `results/raw/EXP-0/audit/audit_2026-11-30.txt`.

## 4. EXP-0: Simulator verification and glucose-control PPO pilot

**Period:** 2026-11-30 onwards. **Status:** in progress.

**Objective:** establish a reproducible multi-patient glucose-control environment using the inherited SimGlucose simulator and Stable-Baselines3 PPO. The environment must support controlled comparisons between learned policies, policy ensembles and the inherited basal-bolus reference controller under virtual-population shift.

### 4.1 Simulator and population (30 November to 4 December)

SimGlucose 0.2.11, pinned upstream revision `a6f6777586c860457a2a1e6cce6d0bd3fd33d1cc`. The inherited physiological model, sensor, pump, meal-scenario generator and reference controller remain unmodified. Project-specific environment orchestration will be implemented separately under `src/envs/`.

| Cohort | Patient identifiers | Count |
|---|---|---:|
| Adults | adult#001 to adult#010 | 10 |
| Adolescents | adolescent#001 to adolescent#010 | 10 |
| Children | child#001 to child#010 | 10 |

Parameter files: `Quest.csv`, `pump_params.csv`, `sensor_params.csv`, `vpatient_params.csv`. No SimGlucose Gymnasium registry IDs were found.

Inherited class: `T1DSimGymnaisumEnv` (upstream spelling). The constructor accepts `patient_name`, `custom_scenario`, `reward_fun`, `seed`, `render_mode`; reset accepts `seed`, `options`; step accepts `action`.

### 4.2 Initial single-patient interaction

adult#001, constructor seed 42, fixed zero-action policy.

| Property | Observed value |
|---|---|
| Observation space | Box(0.0, 1000.0, (1,), float32) |
| Action space | Box(0.0, 30.0, (1,), float32) |
| Sample interval | 3 min |
| Initial CGM / simulated BG | 124.65735 / 139.863126 mg/dL |
| Initial simulated time | 2018-01-01 13:00 |
| First zero-action reward | 0.023102783 |
| First-step terminated / truncated | False / False |

Environment construction, reset and transition execution passed. This establishes basic functionality, not effective glucose regulation. An earlier log version recorded first-step CGM 124.59329 and BG 139.701275 mg/dL; both values require confirmation against the original output before use `[VERIFY]`.

### 4.3 Deterministic replay and dependency regression (4 to 5 December)

Command:

```bat
python scripts\smoke_simglucose.py --config configs\smoke_simglucose.json
```

Configuration: adult#001, constructor seed 42, fixed zero action, 1440 simulated minutes, 3-minute interval, 480 maximum decision steps, two fresh simulator instances per installation stage. Implementation: `scripts/smoke_simglucose.py`, `configs/smoke_simglucose.json`.

| Metric | Initial simulator | After SB3/PyTorch | After Zoo/dateutil change |
|---|---:|---:|---:|
| Completed steps | 480 | 480 | 480 |
| Simulated duration (min) | 1440 | 1440 | 1440 |
| Terminated / truncated | False / False | False / False | False / False |
| Horizon reached | True | True | True |
| Rollout 1 runtime (s) | 4.3681062 | 5.7513234 | 5.1870900 |
| Rollout 2 runtime (s) | 4.6022940 | 5.5354823 | 5.2113812 |
| Mean runtime (s) | 4.4852 | 5.6434 | 5.1992 |
| First-rollout steps/s | 109.8874 | 83.4591 | 92.5374 |
| Within-stage deterministic replay | Pass | Pass | Pass |

Raw directories under `results/raw/EXP-0/smoke/`: `20261204T223440400267Z/` (initial), `20261205T004703411546Z/` (post-SB3), `20261205T012149331405Z/` (post-Zoo). Each contains the configuration, `rollout1.csv`, `rollout2.csv` and a summary.

Cross-installation comparison used pandas `DataFrame.equals()` on the initial and each subsequent `rollout1.csv`. Both returned `True`, with shape (480, 13) on both sides.

**Interpretation and limitations:** functional execution and recorded-trajectory equivalence are established for one patient, one seed and one fixed action sequence. The repeated executions are not independent statistical replicates. Effective glucose control and general determinism are not established. Runtime was not controlled for system load, so differences cannot be attributed to package changes. Simulator-only throughput is not PPO training throughput. Identical exogenous disturbances across different controller actions remain unverified. Exact smoke execution commits `[VERIFY]`. adult#001 and seed 42 are reserved for development, not held-out testing.

### 4.4 Interface and source audit (updated 2026-12-07)

Inherited sources inspected: `simglucose/envs/simglucose_gym_env.py`, `simglucose/simulation/env.py`, `simglucose/actuator/pump.py`, `simglucose/controller/basal_bolus_ctrller.py`, `simglucose/controller/base.py`. Copies are in the ignored `scratch/upstream_src/`. No installed upstream source file was modified.

**Existing Gymnasium wrapper**

- The observation is a single CGM measurement.
- The action is a scalar basal insulin rate, mapped internally to `Action(basal=action, bolus=0)`.
- Reset calls `super().reset(seed=seed)` but does not explicitly propagate that seed to the underlying legacy simulator.
- It returns `truncated=False`, leaving horizon enforcement to an external TimeLimit wrapper.
- It supports selecting a patient from a supplied list. Our implementation must additionally enforce the experimental patient partitions and provide auditable episode-level patient and scenario assignments.

**Native simulator**

`T1DSimEnv(patient, sensor, pump, scenario)`. Its step method accepts an action with separate basal and bolus components. For each internal increment it retrieves the meal disturbance, processes basal and bolus through the inherited pump, combines the delivered insulin, advances the patient state, and obtains simulated BG and CGM. The external step averages meal, insulin, simulated BG and CGM over the sampling interval.

- Termination occurs when interval-averaged simulated BG is below 10 or above 600 mg/dL.
- The default reward is `risk_diff`: the reduction in consecutive CGM-derived risk (previous risk minus current risk).
- Native info includes patient identity, sampling interval, meal disturbance, timestamp, simulated BG, latent physiological state and glucose-risk indices. Latent state and simulated BG must not enter the PPO observation or the `info` available to learned policies.

**Reset and random-number generation**

The inherited wrapper derives separate seeds for the sensor, meal scenario and patient initialisation. It generates an initial random integer in the range 0 to 999 and derives component seeds with the inherited Gym hashing function. Distinct episode seeds can therefore yield the same derived seed, which is a limitation for large seed banks. The adapter should explicitly manage and record component-level seeds and construct fresh seeded instances. Adapter reset determinism and exogenous disturbances across divergent actions must be tested.

The native reset resets patient, sensor, pump and scenario and reconstructs the internal histories. It measures CGM in `_reset()` and again before returning the initial observation; the adapter must preserve and test the intended reset semantics.

**Pump action processing**

For each of basal and bolus, `InsulinPump` converts the requested rate from U/min to pmol/min, quantises it with that component's increment, converts back to U/min, and applies component-specific minimum and maximum bounds. The simulator then sums the processed rates. Combining the two components before pump processing cannot be assumed equivalent to native basal-bolus execution, which motivates a shared native action-execution interface for all compared controllers. Exact pump bounds, increments and applied-action accounting remain to be verified during adapter implementation.

**History alignment**

The simulator stores an initial observation before the first executed action, so its glucose and timestamp histories have one more entry than the insulin and meal histories. The inherited history export may therefore misalign observations and actions. Project rollout records must distinguish pre-action observations, executed actions, interval outcomes and post-action observations, and log transition timestamps explicitly.

### 4.5 Basal-bolus reference controller

`BBController` uses the current CGM, patient identity, meal information (g/min), sampling interval and patient-specific parameters (average parameters are used when a patient-specific entry is unavailable).

- Basal rate comes from patient-specific steady-state insulin and body-weight parameters where available.
- Bolus uses meal information, carbohydrate ratio, correction factor and glucose measurements. It is calculated only when the supplied meal value is positive, and the glucose correction term applies only when glucose exceeds 150 mg/dL.
- The bolus amount is divided by the sampling interval to give a rate in U/min.
- It returns separate basal and bolus components.

**Experimental implications:** the reference controller has access to information not necessarily available to the learned PPO policies, so it is a privileged reference controller, not an information-matched learned baseline. The native step output reports meal disturbance averaged over the completed interval; using it for the next control decision differs from advance knowledge of a future meal. The project must document and test which meal information the reference receives. All standalone and gated reference executions must use the same information convention and native action processing.

### 4.6 Patient partitioning (2026-12-07)

Partitions were fixed before any glucose-control PPO training to prevent patient-level leakage.

Implementation: `scripts/create_patient_splits.py`, `manifests/patient_splits.json`, `tests/test_patient_script.py` (the filename reflects the module reported in the unittest output). Generation uses the proposed fixed seed 70077 and a local Python random-number generator. adult#001 is explicitly reserved for training/development; the remaining adults are allocated without reference to glucose-control performance. Exact assignments are held in the manifest, not duplicated here.

| Partition | Cohort | Patients |
|---|---|---:|
| Training | Adult | 6 |
| Validation | Adult | 2 |
| Held-out test | Adult | 2 |
| Held-out test | Adolescent | 10 |
| Held-out test | Child | 10 |
| Total | All cohorts | 30 |

Roles: training adults for PPO optimisation; validation adults for development decisions, model selection and threshold calibration; held-out adults for within-cohort generalisation; adolescents and children for cross-cohort population shift. No adolescent or child patient may be used for learned-policy training, observation-normalisation fitting, checkpoint selection or threshold calibration. The held-out adult sample is small and needs cautious interpretation.

**Unit tests (2026-12-07):**

```bat
python -m unittest discover -s tests -v
```

The first invocation discovered zero tests ("Ran 0 tests", "OK"), which is not a validation. A later invocation ran six tests: `Ran 6 tests in 0.001s`, `OK`.

| Test | Verified property | Result |
|---|---|---|
| test_adult_only_development | Training and validation contain adults only | Pass |
| test_complete_population | All expected patient IDs are represented | Pass |
| test_development_patient | adult#001 belongs to training | Pass |
| test_patient_counts | Partition sizes match the design | Pass |
| test_patient_disjointness | No duplicate or overlapping assignments | Pass |
| test_test_cohort_labels | Test patients carry the correct cohort labels | Pass |

6/6 passed. These establish structural validity of the manifest only. They do not show that the environment, training pipeline and evaluation scripts enforce it. Environment-level partition enforcement and scenario-level leakage tests are outstanding. Manifest contents and the generation seed should be checked against the committed files.

### 4.7 Environment adapter design

Decision: develop a thin project-specific Gymnasium adapter around the native inherited SimGlucose components. It will not modify the physiological simulator, sensor model, pump implementation or PPO optimisation algorithm.

Proposed responsibilities:

- Enforce permitted patient partitions.
- Construct explicitly seeded simulator instances.
- Provide a consistent observation representation.
- Preserve native basal-bolus action execution.
- Enforce a predefined episode horizon.
- Distinguish physiological termination from time truncation.
- Record pre-action and post-action quantities.
- Keep latent simulator information out of PPO observations.
- Support controlled comparisons between learned and reference controllers.

Proposed files: `src/envs/simglucose_env.py`, `src/envs/observation_history.py`, `src/agents/reference_controller.py`. The learned action representation, observation-history length, feature scaling, reward configuration and training budget are provisional and must be set using permitted development data before protocol freeze.

### 4.8 Scenario separation and experimental controls

Patient separation alone does not give independent evaluation conditions. Separate scenario assignments and random-number streams are required for patient initialisation, meal disturbances, sensor noise, training randomness, and stochastic controller and gating decisions. Controller comparisons should use matched virtual patients and exogenous scenarios. Identical initial seeds alone do not prove identical exogenous disturbances under different controller actions, so pairing must be verified experimentally. The scenario seed manifest, component-level seed derivation and associated tests are `[PENDING]`.

### 4.9 Glucose-control PPO pilot

Status: `[PENDING RUN: EXP-0]`. No glucose-control PPO results exist.

The pilot will establish whether PPO can learn competent glucose regulation with the project adapter. Planned development comparisons, on permitted development patients and controlled scenarios: fixed zero-action controller, random-action controller, single trained PPO controller, and the inherited basal-bolus reference controller.

It will assess learning behaviour, time below range, time in range, time above range, episode completion and early termination, actual training throughput, and feasibility of the planned independent ensemble budget. Pilot acceptance criteria and training budget must be documented before interpreting pilot results. No held-out patient outcomes will be used to optimise the controller or its training configuration.

### 4.10 Verification status

| Verification | Status |
|---|---|
| Simulator installation and imports | Pass |
| Single-step simulator execution | Pass |
| Full 24-hour simulator execution | Pass |
| Fixed-action deterministic replay | Pass |
| Dependency regression trajectory equality | Pass |
| Inherited simulator API inspection | Complete |
| Native action processing inspection | Complete |
| Reference-controller source inspection | Complete |
| Patient partition structural validation | 6/6 passed |
| Environment-level patient enforcement | Pending |
| Scenario seed disjointness | Pending |
| Multi-patient deterministic reset | Pending |
| Exogenous disturbance pairing | Pending |
| Native action execution equivalence | Pending |
| Reference-controller meal timing | Pending |
| Observation-history implementation | Pending |
| Episode horizon and termination tests | Pending |
| Glucose-control PPO training | Pending |
| Independent glucose-control pilot evaluation | Pending |

### 4.11 Next implementation steps

- [ ] Verify and commit the patient manifest and partition tests.
- [ ] Define disjoint scenario seed banks.
- [ ] Implement the native SimGlucose environment adapter.
- [ ] Implement common controller action execution.
- [ ] Verify pump bounds, units and applied insulin rates.
- [ ] Establish reference-controller meal information timing.
- [ ] Implement observable glucose and action history.
- [ ] Test deterministic reset across development patients.
- [ ] Verify paired exogenous disturbances across controllers.
- [ ] Verify physiological termination and horizon truncation.
- [ ] Test standalone and gated reference-controller equivalence.
- [ ] Define and execute the glucose-control PPO pilot.
- [ ] Measure actual training throughput.
- [ ] Evaluate pilot feasibility before formal ensemble training.

## 5. EXP-R: PPO benchmark reproduction (5 December)

**Objective:** reproduce documented continuous-control performance using unchanged inherited PPO and Zoo hyperparameters, with independent training runs and a paired random-action control.

**Run ID:** `20261205T173151765392Z`.

### 5.1 Preparation

**PPO software diagnostic.** One CPU Pendulum-v1 environment, seed 42, MlpPolicy, `n_steps=256`, batch size 64, 1024 requested and observed steps, remaining SB3 defaults. Run with an ad hoc Python command, not the formal benchmark. Monitor and DummyVecEnv wrappers were applied automatically.

| Steps | Recent mean training return | Logged FPS |
|---:|---:|---:|
| 256 | -1190 | 2361 |
| 512 | -1270 | 1209 |
| 768 | -1280 | 1039 |
| 1024 | -1260 | 949 |

Mean episode length 200; final displayed explained variance 0.0352; approximate KL 0.0013233717. A PyTorch tensor diagnostic returned `[1., 4., 9.]`. The diagnostic ran without exception; no independent evaluation or learning claim was made. Terminal archival `[PENDING]`.

**Pinned Zoo source audit.** Zoo v2.3.0 was cloned into `scratch/rl-baselines3-zoo/`; HEAD matched `e06914e9835b8f3233b18d59943b1464b89ddb90` and the installed package is pinned to that commit. The official training and evaluation CLI help ran successfully.

Sources:

- [Pinned PPO configuration](https://github.com/DLR-RM/rl-baselines3-zoo/blob/e06914e9835b8f3233b18d59943b1464b89ddb90/hyperparams/ppo.yml)
- [Pinned benchmark table](https://github.com/DLR-RM/rl-baselines3-zoo/blob/e06914e9835b8f3233b18d59943b1464b89ddb90/benchmark.md)
- [Benchmark implementation](https://github.com/DLR-RM/rl-baselines3-zoo/blob/e06914e9835b8f3233b18d59943b1464b89ddb90/rl_zoo3/benchmark.py)
- [Evaluation implementation](https://github.com/DLR-RM/rl-baselines3-zoo/blob/e06914e9835b8f3233b18d59943b1464b89ddb90/rl_zoo3/enjoy.py)

The pinned table reports PPO mean return **-172.225**, episode SD **104.159**, 100k requested training steps, 150,000 evaluation steps and 750 episodes. The benchmark computes `np.mean(y)` and `np.std(y)` (ddof=0) over one trained agent's episode returns. Its defaults are evaluation seed 0, one evaluation environment and two threads. The source confirms deterministic prediction for Pendulum by default. Exact historical training-model provenance is unresolved.

Pendulum-v1 installed interface: observation Box([-1,-1,-8], [1,1,8], (3,), float32), action Box(-2,2,(1,),float32), 200-step episode limit.

### 5.2 Implementation and experimental design

Project-specific orchestration: `configs/exp_r_pendulum.json`, `scripts/train_pendulum.py`, `scripts/evaluate_pendulum.py`; methodology in `protocol.md`. Training invokes `rl_zoo3.train`. Evaluation loads frozen SB3 PPO models, verifies SHA-256 hashes and checks matched initial observations. No inherited optimisation code was changed.

| Setting | Value |
|---|---|
| Policy | MlpPolicy |
| Training seeds | 101, 201, 301 |
| n_envs / vectorisation | 4 / DummyVecEnv |
| Requested training steps per model | 100,000 |
| n_steps / n_epochs | 1024 / 10 |
| gamma / gae_lambda | 0.9 / 0.95 |
| learning_rate / clip_range | 0.001 / 0.2 |
| ent_coef | 0.0 |
| use_sde / sde_sample_freq | True / 4 |
| Other PPO settings | Inherited defaults; resolved configuration archived |
| Device / threads | CPU / 2 |
| Tuning / checkpoint selection | None / final model |
| Evaluation | Deterministic PPO; uniform random-action control |
| Evaluation reset seeds | 10000 to 10749, shared across policies |
| Random-action RNG seeds | 20000 to 20749 |
| Evaluation budget | 750 episodes, 150,000 transitions per policy |
| Primary metric | Undiscounted cumulative episode return |

Base training seeds were spaced apart to avoid overlapping consecutive initial environment seed assignments. The per-episode evaluation seed bank differs from the upstream default single starting seed. This is a reproduction of the documented configuration, not an exact historical replication.

Commands:

```bat
python scripts\train_pendulum.py --config configs\exp_r_pendulum.json
python scripts\evaluate_pendulum.py --run-dir results\raw\EXP-R\20261205T173151765392Z
```

### 5.3 Training and debugging

All three training runs completed with identical interaction budgets. Each rollout holds 4096 transitions; 25 complete buffers give 102,400 actual steps (2.4% above the requested budget).

| Seed | Actual steps | Training runtime (s) | Final logged return | Explained variance | Value loss | FPS |
|---|---:|---:|---:|---:|---:|---:|
| 101 | 102400 | 80.497571 | -216 | `[VERIFY]` | `[VERIFY]` | `[VERIFY]` |
| 201 | 102400 | 88.842411 | -193 | 0.999 | 0.156 | 1298 |
| 301 | 102400 | 83.425599 | -182 | 1.000 | 0.068 | 1384 |

Total training interactions: 307,200. Total recorded subprocess runtime: 252.765581 s. Runtimes include process startup and model saving and exclude independent evaluation and later model verification. Final logged returns, explained variance, value loss and FPS are rounded rolling training-log statistics, distinct from held-out evaluation returns. Seed 301's recent mean return improved from about -1260 at 4096 steps to -182 at 102,400 steps; seed 201 also improved substantially.

**Evaluator debugging.** The first evaluation failed after saving the random-baseline episodes with `KeyError: 'episode_returns'` (the column is `episode_return`). Code inspection also found `determinstic` instead of `deterministic` in the PPO prediction call. The corrected evaluator (`e378ed6`) produced all four policy summaries with no change to the intended design and no retraining. Failed-attempt archive path `[VERIFY]`.

### 5.4 Held-out evaluation results

| Policy | Mean return | Episode SD (ddof=0) | Episodes | Steps | Eval runtime (s) | Mean paired gain vs random |
|---|---:|---:|---:|---:|---:|---:|
| Zoo documented reference | -172.225 | 104.159 | 750 | 150000 | Not available | Not available |
| Random | -1221.495788 | 280.766076 | 750 | 150000 | 5.7013 | n/a |
| PPO 101 | -172.982266 | 113.163638 | 750 | 150000 | 28.2663 | 1048.513522 |
| PPO 201 | -184.392809 | 141.092703 | 750 | 150000 | 28.8589 | 1037.102979 |
| PPO 301 | -172.675476 | 109.536584 | 750 | 150000 | 29.3225 | 1048.820312 |

Own evaluation totals: 3000 episodes (2250 PPO, 750 random), 600,000 transitions. Shared initial conditions support paired comparisons. There are three independent training replicates, not 2250.

### 5.5 Independent analysis and verification

Script: `scripts/analyse_pendulum.py`, run ID `20261205T173151765392Z`. It independently verified saved-model SHA-256 hashes, equal training budgets across policies, matched evaluation initial observations, episode-level means and SDs, paired return differences relative to random actions, and agreement with the original evaluation summaries. All 12 Zoo monitor CSVs and the corresponding resolved training configurations and arguments were archived.

The first analysis run raised an `AttributeError` because `json.load()` was used to parse a string; replacing it with `json.loads()` fixed the monitor-header parsing. No experimental data, model parameters or evaluation conditions changed.

| Verified aggregate metric | Value |
|---|---:|
| Independent PPO training runs | 3 |
| Total training transitions | 307200 |
| Total training subprocess runtime (s) | 252.765581 |
| Mean evaluation return (mean of three policy means) | -176.683517 |
| Between-seed sample SD (ddof=1) | 6.678204 |
| Zoo reference mean | -172.225 |
| Signed reference discrepancy | -4.458517 |
| Relative reference discrepancy (%) | 2.588774 |
| Mean improvement over random | 1044.812271 |
| Mean cumulative cost reduction vs random (%) | 85.535479 |

Cost reduction is 100 x (1 - abs(PPO mean)/abs(random mean)); higher (less negative) return is better.

### 5.6 Figures

Generated reproducibly from the archived records:

- `analysis/exp_r_learning_curves.pdf` and `.png`
- `analysis/exp_r_evaluation_returns.pdf` and `.png`

Training curves use a rolling mean over 100 completed episodes. All three runs improved substantially and broadly stabilised. The evaluation box plots show clear improvement over random control while keeping occasional poor episodes visible. Seed 201 had an extreme negative evaluation return despite competent average performance; the failure mechanism was not investigated. This illustrates the limits of relying on mean performance alone. It does not establish uncertainty or distribution shift as the cause of individual poor outcomes.

### 5.7 Interpretation, limitations and conclusion

All trained PPO policies outperformed random actions substantially on mean episode return. The reproduced mean was 4.459 return units below the documented reference, which supports descriptive reproduction of competent continuous-control performance. It does not demonstrate formal statistical equivalence: no equivalence margin was registered, the reference is one trained model, and the original training provenance and evaluation seeding differ or are unknown. Episode SD and between-seed SD quantify different sources of variability, and three independent seeds limit inference. Pendulum performance does not establish glucose-control effectiveness.

EXP-R is scientifically complete. The inherited PPO implementation learned effective continuous-control behaviour and agreed descriptively with the documented Zoo benchmark. No further Pendulum training or hyperparameter tuning is planned. The substantive glucose-control contribution remains unevaluated.

### 5.8 Evidence locations and remaining tasks

Run directory: `results/raw/EXP-R/20261205T173151765392Z/`, containing `config.json`, `metadata.json`, seed-specific `training_summary.json` and `training_log` files, and `evaluation/` with `random_baseline.csv`, `ppo_seed_101.csv`, `ppo_seed_201.csv`, `ppo_seed_301.csv`, `policy_summary.csv` and `aggregate_summary.json`.

Model directory: `results/checkpoints/EXP-R/20261205T173151765392Z/` (ignored by Git). Retain model hashes and give marker-accessible links for large checkpoints instead of including them in the supplementary ZIP.

Remaining: publish accessible checkpoint links; complete final source citations; record the final analysis commit.

## 6. Main-study protocol decisions (not yet frozen)

### 6.1 Proposed comparisons and controls

| ID | System | Role |
|---|---|---|
| A | Single PPO | Standard learned baseline |
| B | Frozen ensemble mean, no deferral | Ungated comparator |
| C | Same ensemble, disagreement-guided reference deferral | Proposed contribution |
| D | Reference controller only | Context and fallback sanity check |
| F | Same ensemble/reference, seeded random deferral | Central allocation control |
| G | Same ensemble/reference, observable-risk score deferral | Secondary allocation comparator |

Candidate design: six adult training, two adult validation and two adult test patients; all ten adolescents and ten children test only (patient assignments now in the manifest, section 4.6). Disjoint scenario seed banks are `[PENDING]`. Three independently trained members per ensemble; three independent ensembles as the reduced-scale option (five is the playbook target), subject to pilot budget and explicit justification. B, C, F and G use exactly the same frozen models and fallback. A vs B may have unequal training compute; acknowledge this or add a compute-matched A+ if feasible.

Primary proposed outcome: simulated BG time below 70 mg/dL (TBR), paired C minus F difference in percentage points, equally weighted by patient and reported separately by cohort. Supporting C minus B contrast; G comparison; TIR, severe hyperglycaemia and completion trade-offs. Record TBR <54, TIR 70 to 180, TAR >180 and >250, intervention rates, return, exposure and completion. Define interval weighting, missing-time bounds and aggregation before test. With two held-out adults, report descriptive findings rather than population inference.

Use observable histories only; fit any normalisation on training data. Freeze checkpoint selection, thresholds and the risk-score definition using development data. No test patient or scenario leakage. Report realised deferral rates, not just nominal targets. Verify the random gate RNG is independent of the scenario RNG. Test B = C when the gate never fires and C = D when it always fires, under identical fallback state and episode conditions.

### 6.2 Discrepancies to resolve before freeze

The playbook specifies fixed validation-derived threshold and probability grids with descriptive common-support interpolation; the earlier handoff proposed test-rate-only comparator calibration. The playbook specifies a crossed patient/ensemble bootstrap as primary, whereas the earlier handoff proposed patient-level intervals conditional on trained ensembles. Do not silently combine these. Choose and document the primary estimand, matching procedure, tolerance and inference method before any held-out outcome inspection. Until resolved, neither is treated as frozen. No test-outcome threshold tuning.

### 6.3 Main-study steps

1. Implement the multi-patient adapter in `src/envs/simglucose_env.py` and a shared basal/bolus execution path without modifying inherited code. Audit units, clipping, meal timing and observation alignment.
2. Define patient and scenario manifests; test disjointness, reset/replay, exogenous disturbance equivalence, action bounds and observation leakage.
3. Run a glucose PPO pilot on training adults and evaluate on validation adults against random, zero-action and reference controllers. Assess meaningful glucose control, failure rates and actual training throughput; record go/no-go and budget rationale.
4. Implement independent ensemble training and the shared evaluator, disagreement, random and risk-score gates. Verify fallback equivalence, deferral accounting, normalisation freeze, termination and metrics using tests.
5. Freeze primary operating point, comparison grid, statistics and the full protocol before held-out evaluation. Preserve all raw results, including failures and adverse or null outcomes.

## 7. Coursework compliance and milestones

The brief (Section 4) specifies the mandatory requirements; this log is supporting evidence, not a replacement for the paper and supplementary materials.

| Mandatory requirement | Current evidence / outstanding work |
|---|---|
| Cited source paper and repository/version | Source pins recorded; verify full PPO, SB3, SimGlucose and related-work citations |
| Stated task or hypothesis | Working question defined; final protocol pending |
| Working baseline | Pendulum PPO demonstrated; glucose PPO baseline pending |
| Published result reproduction | EXP-R descriptive reproduction complete; checkpoint links, citations and final analysis commit pending |
| Distinct original contribution | Planned allocation study; implementation and novelty verification pending |
| Controlled baseline/contribution comparison | EXP-R paired control complete; main-study comparisons pending |
| Quantitative and relevant qualitative evidence | EXP-R results recorded; glucose experiments and analyses pending |
| Critical discussion | EXP-R limitations recorded; main-study discussion pending |
| Complete paper within page limit | Pending |
| Supplementary folder and accessible repository | Repository created; final reproducible package pending |

### Submission and integrity checklist

- Confirm module-leader topic approval, the exact Canvas deadline and the latest brief. Brief Section 1 states Monday 11 January 2027; the cover release date is inconsistent (13 January 2027). Do not publish private correspondence.
- Paper: 6 to 12 pages inclusive of figures and references, two columns, 15 required elements in order: title; author/CID/repo; abstract (150 to 250 words); keywords (4 to 6); introduction with numbered contributions; related work; methodology; experimental design; results; discussion; limitations; conclusion; code/data availability; acknowledgements; references.
- Submit `FirstName_LastName.pdf` and `FirstName_LastName_supplementary.zip`. Include code, run configs, raw results and logs, figure-generation scripts, final figures, dependency file, licence and attribution information. Link large datasets and checkpoints instead of bundling them. The README must cover installation, versions, commands, seeds, hyperparameters, hardware and runtime, figure and table regeneration, limitations, attribution and contribution boundaries.
- Keep the paper out of the public repository until marked. The repository link on page one must work without login from the deadline until marks are returned; identify the matching final submission commit or tag.
- Acknowledge actual generative AI use in the paper and README, including tool and version, publisher, URL and purpose; disclose actual agents, plugins and MCP servers used, their builders, sources and roles. Acknowledge collaboration if applicable. No fabricated citations or results. Required confirmation: "I confirm that the submitted work is my own and that every reported result comes from my own logged runs."
- Resolve parameter-data provenance and licences and exact-release licence evidence; verify related literature and the contribution before claiming novelty.

| Target | Date / status |
|---|---|
| Software setup and benchmark execution | Complete as of 5 Dec; EXP-R closing tasks in section 5.8 |
| Glucose pilot go/no-go | Proposed 9 Dec; confirm feasibility |
| Protocol freeze | 13 Dec 2026 |
| Experiment freeze | 3 Jan 2027 |
| Target submission | 8 Jan 2027 |
| Coursework deadline | 11 Jan 2027, exact time `[VERIFY]` on Canvas |

**Priority:** finish the EXP-R closing tasks without further Pendulum tuning, then implement and test the glucose adapter. Cut optional extensions before required comparisons, independent repeats or reproducibility evidence.

## 8. Outstanding provenance and compliance

- Patient parameter data provenance and redistribution terms: `[PENDING]`.
- Licence evidence for exact experimental dependency versions: `[PENDING]`.
- Patient partition implementation commit: `[PENDING]`.
- Raw terminal evidence for the latest source audit and tests: repository archival `[PENDING]`.
- Final observation and action specifications: `[PENDING]`.
- Clean reinstall from `requirements-lock.txt`: `[PENDING]`.
- Protocol freeze: targeted for 2026-12-13.

No conclusion concerning disagreement-guided deferral, population-shift robustness or clinical effectiveness can yet be drawn.
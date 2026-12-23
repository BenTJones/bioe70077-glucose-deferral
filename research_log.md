# Research log

**Module:** BIOE70077 — Reinforcement Learning for Bioengineers  
**Institution:** Imperial College London  
**Working title:** Does Policy Disagreement Improve Intervention Allocation Under Population Shift? A Virtual-Patient Study of RL for Glucose Control.  
**Last updated:** 2026-12-09  
**Status:** EXP-R scientifically complete; analysis pushed (user confirmed). EXP-0 adapter and scenario management verified, 22/22 tests passed. Reference-controller integration and glucose PPO pilot are next.

## 1. Scope and record conventions

**Coursework task:** For a fixed PPO ensemble, does disagreement-guided deferral to the same reference controller reduce simulated hypoglycaemia relative to ungated control and random deferral at comparable realised intervention rates on unseen virtual patient cohorts?

The candidate contribution is a controlled investigation of intervention allocation under population shift, not a new PPO optimisation algorithm. Disagreement is a proxy, not calibrated epistemic uncertainty. All glucose experiments are simulation-only; no clinical safety or treatment claims are made.

- `[PENDING]`: work or decision not completed; `[VERIFY]`: evidence or claim requiring confirmation.
- This is a consolidated record; Git retains earlier revisions. Preserve failed runs, negative results, deviations and original raw outputs.
- `protocol.md` and committed experiment configurations define experimental methods; this log records execution, findings and decisions. Proposed main-study settings below are not a frozen protocol.
- Every reported result must be traceable to a logged run, with configuration, seed, code revision, dependencies, hardware, runtime and raw evidence.

## 2. Experiment register

| ID | Purpose | Status |
|---|---|---|
| EXP-R | Documented Zoo Pendulum PPO reproduction | Complete; analysis pushed; checkpoint links and final provenance checks remain |
| EXP-0 | Simulator verification and glucose PPO pilot | In progress: simulator, partitions, adapter and initial pairing verified; reference integration and pilot next |
| EXP-1 | Independent PPO ensemble training | Pending |
| EXP-2 | Adult validation and gate calibration | Pending |
| EXP-3 | Held-out adult and shifted-cohort evaluation | Pending |
| EXP-4 | Realised-rate comparison | Pending |
| EXP-5 | Disagreement and failure-mechanism analysis | Pending |
| EXP-6 | Robustness and sensitivity analysis | Pending |

## 3. Software, hardware and provenance (30 November–5 December)

### Repository checkpoints

Repository: `https://github.com/BenTJones/bioe70077-glucose-deferral`, branch `main`.

| Commit | Recorded milestone |
|---|---|
| `349ad53` | Initial repository; push confirmed |
| `a193407` | PPO environment and trajectory verification; push confirmed |
| `a695137` | Post-Zoo regression and dependency checkpoint; push confirmed |
| `196ecea4a659e0ac6bcec19750df14de404ad832` | EXP-R training implementation |
| `e378ed6` | Evaluation correction and training record |
| `200757a` | EXP-R evaluation results |
| `2ee2c54` | Consolidated research log; push confirmed |
| `[VERIFY]` | Final EXP-R analysis commit; user confirms pushed |
| `[VERIFY]` | Patient partition, adapter and scenario implementation commits; latest push not independently confirmed |

Inherited packages and the upstream Zoo clone are kept separate from project-specific code. `.venv/`, `scratch/`, large checkpoints and the coursework paper are excluded from Git. Review logs for personal paths before public release. Preserve original records privately if redaction is required.

### Hardware and verified software stack

| Item | Value |
|---|---|
| CPU | Intel Core i7-13700H (13th generation) |
| Logical processors | 20 |
| Physical memory | 16,109 MB |
| Platform string | Windows-10-10.0.26200-SP0 (initial); Windows-10-10.0.26300-SP0 (EXP-R summaries) |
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

The final `requirements-lock.txt` contains the complete dependency snapshot, exported using `python -m pip freeze --all`. `pip check` passed. Clean reinstall from the lock remains [PENDING]. `nvidia-smi` was unavailable; physical GPU availability was not established. CPU-only PyTorch reported CUDA unavailable and 14 default threads during its initial diagnostic, distinct from the two-thread EXP-R setting. Glucose-training thread count remains [PENDING].

### Dependency history and deviations

| Date | Issue or decision | Outcome |
|---|---|---|
| 30 Nov | Python 3.12.7 import failed with `ModuleNotFoundError: No module named 'distutils'` in legacy dependency stack | Recreated `.venv` with Python 3.11.9; import and dependency checks passed |
| 30 Nov | Precautionary NumPy and pandas pins | Retained; compatibility without pins not tested |
| 5 Dec | SB3 dry-run proposed torch 2.15.0 and setuptools 84.2.1 | Instead installed torch 2.3.1 CPU and SB3 2.3.2 while preserving setuptools 65.5.0 |
| 5 Dec | Zoo dry-run failed: `typepy[datetime]` required dateutil >=2.8,<3, conflicting with 4.0.0 constraint | Changed only the dateutil constraint to 2.9.0.post0; installation, imports, dependency checks and simulator regression passed |

Preserved snapshots: `requirements-simglucose-lock.txt`, `requirements-pre-zoo-lock.txt` (verify pre-Zoo contents), `constraints-rl.txt`, `constraints-zoo.txt`. PyTorch CPU wheels were installed using `https://download.pytorch.org/whl/cpu`; document this index in installation instructions.

### Inherited source and licences

| Component | Experimental version / revision | Licence evidence |
|---|---|---|
| SimGlucose | `a6f6777586c860457a2a1e6cce6d0bd3fd33d1cc` | MIT, Jinyu Xie (2017) |
| Zoo | v2.3.0, `e06914e9835b8f3233b18d59943b1464b89ddb90` | MIT, Antonin Raffin (2019); exact release evidence [VERIFY] |
| SB3 | 2.3.2 | MIT, Antonin Raffin (2019); exact release evidence [VERIFY] |
| Gymnasium | 0.29.1 | MIT, OpenAI (2016), Farama Foundation (2022); exact release evidence [VERIFY] |

Upstream HEADs inspected on 30 November (not experimental pins): SB3 `95a40163c78037363c0390263869236a85814dc8`, Zoo `d802099afb5ad62f75a0336e922416316162c07c`, Gymnasium `69eae3b0f292bf3f2f4da7771c52c82ed5a5c8cd`. Licence copies are in `licences/`; attribution in `NOTICE_third_party.md`. Parameter CSV provenance and redistribution terms remain [PENDING]; do not redistribute separately until resolved. Audit evidence: `scripts/audit_simglucose.py`, `scripts/audit_simglucose_api.py`, `results/raw/EXP-0/audit/audit_2026-11-30.txt`.

## 4. EXP-0 — Simulator audit and engineering checks

### API and population audit (30 November–4 December)

Installed population: 30 virtual patients, ten per cohort (`adult#001–010`, `adolescent#001–010`, `child#001–010`). Parameter files: `Quest.csv`, `pump_params.csv`, `sensor_params.csv`, `vpatient_params.csv`. No SimGlucose Gymnasium registry IDs were found.

Inherited class: `T1DSimGymnaisumEnv` (upstream spelling). Constructor accepts `patient_name`, `custom_scenario`, `reward_fun`, `seed`, `render_mode`; reset accepts `seed`, `options`; step accepts `action`.

| Diagnostic | Observed value |
|---|---|
| Patient / constructor seed | adult#001 / 42 |
| Observation space | Box(0.0, 1000.0, (1,), float32) |
| Action space | Box(0.0, 30.0, (1,), float32) |
| Sample interval | 3 min |
| Initial CGM / simulated BG | 124.65735 / 139.863126 mg/dL |
| Initial simulated time | 2018-01-01 13:00 |
| First zero-action reward | 0.023102783 |
| First-step terminated / truncated | False / False |

The previous log included first-step CGM 124.59329 and BG 139.701275 mg/dL; these two values require confirmation against the original output before use [VERIFY].

**Source findings and consequences:**

- The Gymnasium wrapper exposes scalar basal-only control and one CGM observation. The underlying simulator accepts separate basal and bolus components, separately quantised/clipped by the pump before summation. Passing summed basal-bolus output through the basal channel is not assumed equivalent. A shared execution interface is required.
- Gymnasium reset does not explicitly propagate its seed to the underlying legacy simulator; construct fresh seeded instances for initial pairing. Test adapter reset determinism and exogenous disturbances across divergent actions.
- `BBController` uses CGM, patient identity, meal information, sample interval and patient-specific parameters (average fallback). It is a privileged reference controller; audit meal timing, state and switching semantics before evaluation.
- Simulator returns interval-averaged BG and CGM. Termination occurs for interval-averaged BG below 10 or above 600 mg/dL. Gymnasium wrapper returns `truncated=False`; impose an external horizon. Retain failures in analyses.
- Default reward is the reduction in consecutive CGM-derived risk (previous risk minus current risk). Do not expose latent state or simulated BG as learned-policy inputs. Current adapter retains BG in diagnostic `info`; the evaluator must pass only the observation to learned policies and only whitelisted causal context to the reference.
- Upstream history export may misalign observations and action/meal records because observations include an initial sample. Log transition timestamps explicitly.

Relevant inherited sources: `simglucose/simulation/env.py`, `simglucose/actuator/pump.py` and upstream Gymnasium wrapper and BBController. Source inspection copies in ignored `scratch/upstream_src/`.

### Deterministic smoke and dependency regression tests (4–5 December)

Command: `python scripts\smoke_simglucose.py --config configs\smoke_simglucose.json`.

Fixed zero-action policy, adult#001, constructor seed 42, 1440 simulated minutes, 3-minute interval, two fresh simulator instances per installation stage. All stages completed 480 steps, without termination or truncation, reached the external horizon and passed within-stage deterministic trajectory equality.

| Installation stage | Rollout 1 (s) | Rollout 2 (s) | Mean (s) | First-rollout steps/s |
|---|---:|---:|---:|---:|
| Initial simulator | 4.3681062 | 4.6022940 | 4.4852 | 109.8874 |
| After SB3/PyTorch | 5.7513234 | 5.5354823 | 5.6434 | 83.4591 |
| After Zoo/dateutil change | 5.1870900 | 5.2113812 | 5.1992 | 92.5374 |

Raw directories under `results/raw/EXP-0/smoke/`:

- `20261204T223440400267Z/` (initial)
- `20261205T004703411546Z/` (post-SB3)
- `20261205T012149331405Z/` (post-Zoo)

Each contains configuration, `rollout1.csv`, `rollout2.csv` and summary. Cross-installation comparisons used pandas `DataFrame.equals()` on the initial and each subsequent `rollout1.csv`; both comparisons returned `True`, with shape (480, 13) on both sides.

**Interpretation:** functional execution and recorded trajectory equivalence established for one patient, seed and fixed action sequence. No independent statistical replicates, effective glucose control or general determinism established. Runtime was not controlled for system load; differences cannot be attributed to package changes. Simulator-only throughput is not PPO training throughput. Exact smoke execution commits [VERIFY]. Reserve the previously inspected adult#001 and seed 42 for development, not held-out testing (subsequently enforced by the manifests below).

### Detailed native source audit (7 December)

The inherited `T1DSimGymnaisumEnv` maps scalar control to `Action(basal=action, bolus=0)`, returns `truncated=False`, and calls Gymnasium reset without explicitly reseeding the underlying simulator. The legacy wrapper can choose from a patient list but derives component seeds from an initial random integer in 0–999, limiting distinct seed realisations. Native `T1DSimEnv(patient, sensor, pump, scenario)` is reused instead.

Native `step()` averages meal (g/min), applied insulin (U/min), BG and CGM over the sensor interval; the inherited termination condition is interval-averaged BG <10 or >600 mg/dL. Reset measures CGM in `_reset()` and again before returning the observation. Histories include an initial glucose/time entry but not an initial action/meal entry, so transition logging must explicitly align pre-action observations, applied actions, interval outcomes and post-action observations. Pump basal and bolus each convert U/min to pmol/min (factor 6000), quantise separately, convert back and clip to channel-specific bounds before summation. Exact bounds and increments require recording; summing requests before processing is not equivalent in general.

`BBController` uses current CGM, patient identity, sampling interval and meal rate (g/min). Basal is derived from patient-specific steady-state insulin and body weight, with an average fallback when no match exists. Bolus is computed only for positive meal input, with glucose correction conditional on CGM >150 mg/dL; the amount is converted to U/min. Its patient-specific parameters and meal input make it a privileged reference. Native `info["meal"]` describes the completed interval, not a future meal. Reference integration must establish a causal timing convention and use identical inputs/state handling in standalone and gated arms. Source audit evidence was supplied via terminal; archive the original output with the run provenance.

### Patient partitioning (7 December)

Files: `scripts/create_patient_splits.py`, `manifests/patient_splits.json`, `tests/test_patient_script.py` (actual unittest module name).

| Partition | Cohort | Count |
|---|---|---:|
| Train | Adult | 6 |
| Validation | Adult | 2 |
| Test | Adult | 2 |
| Test | Adolescent | 10 |
| Test | Child | 10 |

The generation procedure uses a proposed fixed local Python RNG seed 70077, reserving adult#001 for training and allocating the remaining adults without outcome-based selection. Exact IDs and actual generator seed remain to be checked against the committed manifest; do not regenerate the split. Training is for parameter optimisation; validation is for selection/calibration; test cohorts are held out. The adult test n=2 is descriptive.

Initial unittest discovery reported `Ran 0 tests in 0.000s`, which is not a validation. The subsequent run reported `Ran 6 tests in 0.001s`, `OK`: counts, disjointness, complete inventory, adult-only development, adult#001 training membership and cohort labels all passed. These check the manifest structure, not enforcement in the eventual training/evaluation runner.

### Native environment adapter (7 December)

Files: `configs/glucose_env_dev.json`, `src/envs/simglucose_env.py`, `tests/test_simglucose_env.py`.

`GlucoseControlEnv` constructs fresh inherited patient, sensor, pump and scenario components on reset; restricts access to train/validation partitions; records master and component seeds; implements Gymnasium reset/step and common `step_native()` execution; logs requested/applied basal and bolus plus realised insulin rate; distinguishes termination from time truncation. Latent `patient_state` is removed from metadata; BG remains diagnostic metadata, not part of the observation. No upstream implementation is modified.

| Development setting | Value |
|---|---|
| Default partition | Train |
| Sensor / pump | Dexcom / Insulet |
| Horizon / sampling interval | 1440 min / 3 min (480 decisions) |
| Start time | Midnight, fixed rather than upstream randomised hour |
| Random initial BG | Enabled |
| Observation | Single CGM, float32 |
| Learned action | Scalar basal rate, inherited bounds |
| Native action | Separate basal and bolus |
| Reward | Inherited risk_diff |

All settings are provisional for interface verification, not final training settings. SeedSequence derives patient/sensor/scenario seeds. `step()` maps scalar action to native basal with zero bolus; `step_native()` delegates pump and physiological execution to the inherited simulator. Applied rate accounting was checked against simulator history.

Syntax check: `python -m py_compile src\envs\simglucose_env.py tests\test_simglucose_env.py` completed without errors. Full test suite: `Ran 15 tests in 0.700s`, `OK` (6 partition + 9 adapter tests). Adapter tests covered reset, step, patient rejection, seed derivation, deterministic reset and short trajectory, zero-action native equivalence, pump accounting and short-horizon truncation including rejection of stepping after completion.

SB3 `check_env(env, warn=True)` completed with a warning recommending symmetric normalised Box actions in [-1,1]. This is not an API failure; action scaling and justified physical simulator bounds are required before PPO training. Do not merely normalise the entire inherited 0–30 U/min range without justification. Multi-patient replay, dedicated physiological termination tests, observation history and fallback equivalence are not established by these tests.

### Scenario seed management and disturbance pairing (9 December)

New files: `manifests/scenario_splits.json`, `src/envs/scenario_seeds.py`, `tests/test_scenario_seeds.py`, `tests/test_disturbance_pairing.py`. Updated `configs/glucose_env_dev.json`, `src/envs/simglucose_env.py`, `tests/test_simglucose_env.py`.

| Partition | Inclusive first seed | Inclusive last seed | Count |
|---|---:|---:|---:|
| Train | 100000 | 109999 | 10000 |
| Validation | 200000 | 200099 | 100 |
| Test | 300000 | 300099 | 100 |

Diagnostic episode seed 42 is excluded. These are permitted banks, not committed evaluation sample sizes. Training sampling is with replacement from the permitted bank. Explicit episode requests must pass the same membership check as automatically sampled seeds. Gymnasium reset seed controls sampling; master episode seed controls component realisation. Component derivation is delegated to `scenario_seeds.py` using NumPy SeedSequence. All 10,200 master seeds (30,600 derived values) passed uniqueness checks within each of the three component categories, across banks; this does not prove statistical independence or uniqueness for arbitrary future seeds.

**Debugging and regression evidence** (`python -m unittest discover -s tests -v`):

| Run | Outcome | Interpretation / correction |
|---|---|---|
| Initial full suite | 22 tests, 19.161 s, 3 failed subtests | Explicit seeds 42, 200000, 300000 were incorrectly accepted by training environment; moved validation onto both reset pathways |
| Targeted enforcement | 1 test, 0.020 s, OK | All prohibited-seed subtests passed |
| Subsequent full suite | 22 tests, 14.379 s, 7 errors | Old adapter fixtures requested now-prohibited episode seed 42; changed both explicit fixtures to 100000, keeping Gymnasium reset seed and pure derivation tests unchanged |
| Isolated adapter suite | 9 tests, 0.866 s, OK | Updated fixtures verified |
| Final full suite | 22 tests, 15.529 s, OK | 6 patient + 9 adapter + 6 scenario + 1 pairing tests passed |

No leakage controls or scenario boundaries were relaxed. The initial failed subtests belong to one test method, not three distinct methods. The correction and fixture updates are retained as development evidence, not failed scientific policy experiments.

**Exogenous pairing:** two independently constructed simulators, adult#001, master episode seed 100000, Gymnasium reset seed 42, fixed scalar basal diagnostic actions 0.0 and 0.01 U/min, three-minute interval. The actions are simulation-only diagnostic inputs. Initial observations, BG and component seeds matched; corresponding timestamps and meal sequences were identical, with differing BG trajectories.

| Result | Value |
|---|---:|
| Paired decisions | 480 |
| Matched simulated minutes | 1440 |
| Nonzero meal intervals | 2 |
| Recorded meal equality | Pass |
| Physiological trajectory divergence | Pass |

Two nonzero intervals need not represent two distinct meals. Pairing is verified for one patient/seed/action pair only, not every scenario or controller. Matching sensor seeds does not directly prove latent sensor-noise equality. Held-out environment access remains disabled; enforcement for final test evaluation must be implemented explicitly. No glucose PPO was trained.

### EXP-0 — Inherited reference-controller integration (9 December 2026)

**Objective:** Integrate the inherited SimGlucose basal-bolus controller into the project-specific native execution interface without modifying its control algorithm, and verify that the adapter preserves inherited behaviour.

#### Repository provenance

Previously outstanding development commits were established from the local Git history:

| Commit | Milestone |
|---|---|
| `8632471` | Verified PPO reproduction statistics and archived training evidence |
| `b3d3d1a` | EXP-R research log and figure links |
| `560c061` | Patient partition generation and verification |
| `b0f4f48` | Native SimGlucose environment adapter |
| `2baa862` | Scenario separation, disturbance pairing and consolidated research log |

Before reference-controller integration, local `main` and `origin/main` were both at `2baa862`.

#### Inherited source verification

Inspected the installed SimGlucose implementations of `SimObj.simulate()`, `BBController`, `T1DSimEnv.reset()` and `T1DSimEnv.step()`.

The inherited simulation runner calls the controller using the observation, reward, termination flag and metadata returned by the preceding simulator transition. Reset returns zero meal information. Subsequent steps return the average meal rate over

| Verification | Status |
|---|---|
| Installation, smoke, dependency regression, source audit | Passed / complete |
| Patient manifest structure and development rejection | Passed |
| Scenario bank disjointness, finite component uniqueness and development rejection | Passed |
| Adapter reset, short replay, native zero-action equivalence, pump accounting | Passed under tested conditions |
| Horizon truncation and SB3 compatibility | Passed; normalisation warning recorded |
| Meal disturbance pairing | Passed for one full-day pair |
| Multi-patient replay, sensor noise audit and physiological termination test | Not established |
| Reference integration and causal meal timing | Next |
| Observation history, action scaling, outcome metrics | Not implemented |
| Glucose PPO pilot and actual training throughput | Not executed |

**EXP-0 status:** in progress. The engineering checks establish functional interfaces and limited reproducibility, not competent glucose control. Next: inspect inherited runner timing, implement reference integration, define observable history and justified action scaling, implement metrics, then execute a config-driven training/validation pilot. Keep future plans separate from completed results. Archive the latest terminal test and audit evidence, and record actual commits.

### EXP-0 — Observable history representation (9 December 2026)

#### Objective

Replace the single-CGM learned observation with a fixed-length history of observable glucose measurements and applied insulin delivery, addressing partial observability without exposing latent simulator state to the learned controller.

#### Implementation

New or modified project-specific files:

- `src/envs/observation_history.py`
- `src/envs/simglucose_env.py`
- `configs/glucose_env_dev.json`
- `tests/test_observation_history.py`

Implemented a configurable `ObservationHistory` class using fixed-length deques.

The development configuration specifies `history_steps=20`, corresponding to 60 minutes at the three-minute sampling interval.

The observation contains 61 float32 features:

- 21 CGM measurements, including the current measurement.
- 20 previously applied total insulin rates.
- 20 binary history-validity indicators.

All histories use newest-first ordering. CGM is divided by 100. Applied insulin rates are transformed using log1p, with rates numerically expressed in U/min. These fixed transformations require no fitted normalisation statistics.

At episode reset, the initial CGM is repeated across the glucose buffer, and action history and validity indicators are zero-filled. All buffers are cleared before initialisation.

History is updated once per completed simulator transition inside `GlucoseControlEnv.step_native()`. This ensures that standard learned actions and native reference actions both contribute their actual applied insulin rate to subsequent learned observations.

The inherited reference controller continues to receive the original native CGM observation. No inherited physiological, controller or PPO implementation was modified.

#### Verification

Initial syntax compilation failed because the observation-history test file was not present at the specified path. Compilation succeeded after file creation.

Targeted command:

`python -m unittest discover -s tests -p "test_observation_history.py" -v`

Targeted suite: 12/12 tests passed in 0.293 seconds.

Full regression command:

`python -m unittest discover -s tests -v`

Full regression suite: 43/43 tests passed in 30.451 seconds.

All 31 previous regression tests remained successful.

Verified properties include reset padding, temporal alignment, sliding-window behaviour, episode history clearing, observation shape and dtype, input validation, returned-array independence and history updates following both standard and reference actions.

The existing disturbance-pairing test again reported 480 paired decisions, two nonzero meal intervals and 1440 matched simulated minutes.

#### SB3 compatibility

Stable-Baselines3 `check_env(env, warn=True)` completed successfully.

Observation space: 61-dimensional float32 Box, with lower bounds of zero, CGM upper bounds of 10, unbounded insulin-feature upper limits and validity-mask upper bounds of one.

The action space remained the inherited scalar Box(0.0, 30.0, (1,), float32). The existing recommendation to use a symmetric normalised action space remained.

#### Direct observation inspection

Patient: `adult#001`.

Master episode seed: `100000`.

Gymnasium reset seed: `42`.

Observed reset output:

- Shape: `(61,)`.
- Data type: `float32`.
- CGM history: 21 repeated values of 1.4796594.
- Insulin history: 20 zeros.
- Validity mask: 20 zeros.

This is consistent with the intended deterministic reset-padding convention.

#### Interpretation and limitations

The tests establish correct history-buffer mechanics and integration under the tested conditions. They do not establish observation sufficiency, optimal history duration or improved PPO learning.

The 60-minute history and fixed feature transformations are provisional development design choices. Longer-term physiological effects may not be adequately represented.

No observation normalisation statistics were fitted. No glucose PPO was trained or held-out evaluation performed.

**Next:** Audit the inherited pump bounds, units and quantisation, establish justified simulator-specific learned action bounds, implement normalised action mapping and verify its integration.

## 5. EXP-R — PPO benchmark reproduction (5 December)

### Preparation — PPO diagnostic and pinned benchmark (5 December)

### PPO software diagnostic

One CPU Pendulum-v1 environment, seed 42, MlpPolicy, `n_steps=256`, batch size 64, 1024 requested/observed steps, remaining SB3 defaults. Executed using an ad hoc Python command, not the formal benchmark. Monitor and DummyVecEnv wrappers applied automatically.

| Steps | Recent mean training return | Logged FPS |
|---:|---:|---:|
| 256 | -1190 | 2361 |
| 512 | -1270 | 1209 |
| 768 | -1280 | 1039 |
| 1024 | -1260 | 949 |

Mean episode length 200; final displayed explained variance 0.0352, approximate KL 0.0013233717. PyTorch tensor diagnostic returned `[1., 4., 9.]`. PPO diagnostic passed without runtime exception, but no independent evaluation or learning claim was made. Diagnostic terminal archival [PENDING].

### Pinned Zoo source audit

Zoo v2.3.0 cloned into `scratch/rl-baselines3-zoo/`; exact HEAD matched `e06914e9835b8f3233b18d59943b1464b89ddb90`. Installed package pinned to that same commit. Official training/evaluation CLI help executed successfully.

Sources:

- [Pinned PPO configuration](https://github.com/DLR-RM/rl-baselines3-zoo/blob/e06914e9835b8f3233b18d59943b1464b89ddb90/hyperparams/ppo.yml)
- [Pinned benchmark table](https://github.com/DLR-RM/rl-baselines3-zoo/blob/e06914e9835b8f3233b18d59943b1464b89ddb90/benchmark.md)
- [Benchmark implementation](https://github.com/DLR-RM/rl-baselines3-zoo/blob/e06914e9835b8f3233b18d59943b1464b89ddb90/rl_zoo3/benchmark.py)
- [Evaluation implementation](https://github.com/DLR-RM/rl-baselines3-zoo/blob/e06914e9835b8f3233b18d59943b1464b89ddb90/rl_zoo3/enjoy.py)

The pinned table reports PPO mean return **-172.225**, episode SD **104.159**, 100k requested training steps, 150,000 evaluation steps and 750 episodes. The benchmark computes `np.mean(y)` and `np.std(y)` (ddof=0) over one trained agent's episode returns. Its defaults are evaluation seed 0, one evaluation environment and two threads. Source confirms deterministic prediction for Pendulum by default. Exact historical training-model provenance remains unresolved.

Pendulum-v1 installed interface: observation Box([-1,-1,-8], [1,1,8], (3,), float32), action Box(-2,2,(1,),float32), 200-step episode limit.

### Formal benchmark execution

**Objective:** reproduce documented continuous-control performance using unchanged inherited PPO and Zoo hyperparameters, with independent training runs and a paired random-action control.

**Run ID:** `20261205T173151765392Z`.

### Implementation and experimental design

Project-specific orchestration: `configs/exp_r_pendulum.json`, `scripts/train_pendulum.py`, `scripts/evaluate_pendulum.py`; methodology in `protocol.md`. Training invokes `rl_zoo3.train`; evaluation loads frozen SB3 PPO models, verifies SHA-256 hashes and checks matched initial observations. No inherited optimisation code changed.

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
| Evaluation reset seeds | 10000–10749, shared across policies |
| Random-action RNG seeds | 20000–20749 |
| Evaluation budget | 750 episodes, 150,000 transitions per policy |
| Primary metric | Undiscounted cumulative episode return |

Base training seeds were spaced apart to avoid overlapping consecutive initial environment seed assignments. The per-episode evaluation seed bank differs from the upstream default single starting seed. This is a reproduction of documented configuration, not an exact historical replication.

Commands:

```bat
python scripts\train_pendulum.py --config configs\exp_r_pendulum.json
python scripts\evaluate_pendulum.py --run-dir results\raw\EXP-R\20261205T173151765392Z
```

### Training and debugging

All three training summaries report completion and identical budgets. Each rollout contains 4096 transitions; 25 buffers give 102,400 actual steps (2.4% above requested).

| Seed | Actual steps | Subprocess runtime (s) | Final logged return | Explained variance | Value loss | FPS |
|---|---:|---:|---:|---:|---:|---:|
| 101 | 102400 | 80.497571 | -216 | [VERIFY] | [VERIFY] | [VERIFY] |
| 201 | 102400 | 88.842411 | -193 | 0.999 | 0.156 | 1298 |
| 301 | 102400 | 83.425599 | -182 | 1.000 | 0.068 | 1384 |

Total 307,200 transitions; summed recorded subprocess runtime 252.765581 s (startup and saving included, evaluation excluded). Training-log statistics are rounded, not held-out performance. Seed 101 improved from about -1310 at 4096 steps to -216; seed 301 from about -1260 to -182. All three learning curves improved substantially.

Initial evaluation failed after saving random baseline episodes: `KeyError: 'episode_returns'` (correct column `episode_return`); code inspection also identified `determinstic` instead of `deterministic`. Corrected evaluator commit `e378ed6` produced all summaries without retraining or changing intended design. Failed-attempt archive path [VERIFY].

### Held-out evaluation results

| Policy | Mean return | Episode SD (ddof=0) | Episodes | Steps | Eval runtime (s) | Mean paired gain vs random |
|---|---:|---:|---:|---:|---:|---:|
| Zoo documented reference | -172.225 | 104.159 | 750 | 150000 | Not available | Not available |
| Random | -1221.495788 | 280.766076 | 750 | 150000 | 5.7013 | — |
| PPO 101 | -172.982266 | 113.163638 | 750 | 150000 | 28.2663 | 1048.513522 |
| PPO 201 | -184.392809 | 141.092703 | 750 | 150000 | 28.8589 | 1037.102979 |
| PPO 301 | -172.675476 | 109.536584 | 750 | 150000 | 29.3225 | 1048.820312 |

Own evaluation totals: 3000 episodes (2250 PPO, 750 random), 600,000 transitions. Shared initial conditions support paired comparisons. There are three independent training replicates, not 2250.

| Aggregate metric | Value |
|---|---:|
| Mean across three PPO policy means | -176.6835168285218 |
| Between-training-seed sample SD (ddof=1) | 6.678204417450695 |
| Signed difference from Zoo reference | -4.458516828521795 |
| Absolute difference / reference magnitude | 2.5887744685857426% |
| Mean improvement over random | 1044.8122708306014 |
| Reduction in mean cumulative episode cost vs random | 85.53547882738765% |

Independent analysis recalculated the statistics from raw CSVs and agreed with the recorded summaries (roundoff only). The percentage cost reduction is calculated as 100 × (1 − abs(PPO mean)/abs(random mean)); higher (less negative) return is better.

### Independent analysis and figures (completed by 7 December)

`scripts/analyse_pendulum.py` verified saved model SHA-256 hashes, equal training budgets, matched initial observations, episode means and SDs, paired return differences and summary agreement. All 12 Zoo monitor CSVs and resolved configuration/argument files were archived under seed-specific `zoo_training/`. Initial analysis failed with `AttributeError` from using `json.load()` on a string; corrected to `json.loads()` and reran successfully. Explicit episode count/seed/length/finite-return checks were recommended; whether restored in the final script is [VERIFY]. No experimental data, models or conditions were changed.

Outputs under run `analysis/`: `exp_r_learning_curves.pdf` and `.png`, `exp_r_evaluation_returns.pdf` and `.png`, derived training and verified summary files. Learning curves use 100 completed episodes, combining four environments per model by completion timestamp; x-axis counts transitions in completed episodes, not all PPO transitions. The first complete window begins at 20,000 transitions. All runs improved and broadly stabilised (not proof of convergence). Evaluation boxes retain outliers; seed 201 has an extreme negative return, mechanism uninvestigated. No attribution to uncertainty or population shift is supported.

### Interpretation and limitations

All trained PPO policies outperformed random actions substantially on mean episode return. The reproduced mean was 4.459 return units below the documented reference. This supports descriptive reproduction of competent continuous-control performance. It does not demonstrate formal statistical equivalence: no equivalence margin was registered, the original reference is one trained model, and original training provenance and evaluation seeding differ or remain unknown. Episode SD and between-seed SD quantify distinct sources of variability. Three independent seeds limit inference. Pendulum performance does not establish glucose-control effectiveness.

No further benchmark tuning is planned. The substantive glucose-control contribution remains unevaluated.

### Evidence and remaining archival tasks

Run directory: `results/raw/EXP-R/20261205T173151765392Z/`. Contains `config.json`, `metadata.json`, seed-specific `training_summary.json` and `training_log` files, plus `evaluation/`:

- `random_baseline.csv`, `ppo_seed_101.csv`, `ppo_seed_201.csv`, `ppo_seed_301.csv`
- `policy_summary.csv`, `aggregate_summary.json`

Model directory: `results/checkpoints/EXP-R/20261205T173151765392Z/` (ignored by Git). Retain model hashes and provide marker-accessible links for large checkpoints rather than including them in the supplementary ZIP.

Analysis and figures were pushed according to the user's confirmation; exact commit [VERIFY]. No more Pendulum tuning. Remaining packaging/provenance: accessible checkpoint links, final citations, confirm failed attempt archive and exact analysis revision, public metadata privacy review and reproducibility of analysis without locally ignored checkpoints.

## 6. Main-study protocol decisions — not yet frozen

### Proposed comparisons and controls

| ID | System | Role |
|---|---|---|
| A | Single PPO | Standard learned baseline |
| B | Frozen ensemble mean, no deferral | Ungated comparator |
| C | Same ensemble, disagreement-guided reference deferral | Proposed contribution |
| D | Reference controller only | Context and fallback sanity check |
| F | Same ensemble/reference, seeded random deferral | Central allocation control |
| G | Same ensemble/reference, observable-risk score deferral | Secondary allocation comparator |

Candidate design: six adult training, two adult validation and two adult test patients; all ten adolescents and ten children test only. Patient and scenario manifests are implemented and tested (section 4); exact evaluation subset is not frozen. Three independently trained members per ensemble; three independent ensembles as reduced-scale option (five target in playbook), subject to pilot budget and explicit justification. B/C/F/G use exactly the same frozen models and fallback. A vs B may have unequal training compute; acknowledge this or add compute-matched A+ if feasible.

Primary proposed outcome: simulated BG time below 70 mg/dL (TBR), paired C−F difference in percentage points, equally weighted by patient and reported separately by cohort. Supporting C−B contrast; G comparison and TIR/severe hyperglycaemia/completion trade-offs. Record TBR <54, TIR 70–180, TAR >180 and >250, intervention rates, return, exposure and completion. Define interval weighting, missing-time bounds and aggregation before test. With two held-out adults, report descriptive findings rather than population inference.

Use observable histories only; fit any normalisation on training data. Freeze checkpoint selection, thresholds and risk-score definition using development data. No test patient or scenario leakage. Report realised deferral rates, not just nominal targets. Verify random gate RNG is independent of scenario RNG. Test B=C when the gate never fires and C=D when it always fires, under identical fallback state and episode conditions.

**Protocol discrepancies requiring resolution before freeze:** the playbook specifies fixed validation-derived threshold/probability grids and descriptive common-support interpolation; earlier handoff proposed test-rate-only comparator calibration. The playbook specifies crossed patient/ensemble bootstrap as primary, whereas earlier handoff proposed patient-level intervals conditional on trained ensembles. Do not silently combine these approaches. Choose and document the primary estimand, matching procedure, tolerance and inference method before any held-out outcome inspection. Until resolved, neither is treated as frozen. No test-outcome threshold tuning.

### Next implementation steps

1. Integrate the inherited reference controller with causal previous-interval meal context (proposed; verify inherited runner), current CGM and patient identity. Test identical native execution and reset semantics. Keep diagnostic BG/latent state out of learned inputs.
2. Define fixed observation history, padding and scaling; justify simulator action bounds and normalised mapping from literature/development data. Retain inherited reward initially; check its behaviour, including early failure incentives. Re-run tests and SB3 checker.
3. Implement episode metrics with explicit interval denominators, completion and missing-time sensitivity; evaluate reference, zero-action and random controls on development data. Freeze pilot budget and go/no-go criteria before training. Train one PPO on training adults; evaluate frozen model on validation adults only. Measure actual throughput and assess nondegenerate control beyond random, not just return or zero-action improvement.
4. Decide feasible independent ensemble budget and document exploratory pilot findings. Build shared evaluator and disagreement/random/risk gates. Verify fallback extremes, rates, normalisation freeze, independent RNG, paired disturbances, multi-patient reset, termination and aggregation. Implement test access only through a separate frozen evaluation path.
5. Resolve protocol discrepancies and freeze primary operating point, comparison grid and statistical methods before test evaluation. Preserve all outcomes including failures and adverse/null results.

## 7. Coursework compliance and milestones

The supplied brief, Section 4, specifies mandatory requirements; the log is supporting evidence, not a replacement for the required paper and supplementary materials.

| Mandatory requirement | Current evidence / outstanding work |
|---|---|
| Cited source paper and repository/version | Source pins recorded; verify full PPO, SB3, SimGlucose and related-work citations |
| Stated task or hypothesis | Working question defined; final protocol pending |
| Working baseline | Pendulum PPO demonstrated; glucose PPO baseline pending |
| Published result reproduction | EXP-R descriptive reproduction complete; figures generated and pushed; checkpoint links/citations remain |
| Distinct original contribution | Planned allocation study; implementation and novelty verification pending |
| Controlled baseline/contribution comparison | EXP-R paired control completed; main-study comparisons pending |
| Quantitative and relevant qualitative evidence | EXP-R results recorded; glucose experiments and analyses pending |
| Critical discussion | EXP-R limitations recorded; main-study discussion pending |
| Complete paper within page limit | Pending |
| Supplementary folder and accessible repository | Repository created; final reproducible package pending |

### Submission and integrity checklist

- Paper: 6–12 pages inclusive of figures/references, two columns, 15 required elements in order: title; author/CID/repo; abstract (150–250 words); keywords (4–6); introduction with numbered contributions; related work; methodology; experimental design; results; discussion; limitations; conclusion; code/data availability; acknowledgements; references.
- Submit `FirstName_LastName.pdf` and `FirstName_LastName_supplementary.zip`. Include code, run configs, raw results/logs, figure-generation scripts, final figures, dependency file, licence and attribution information. Link large datasets/checkpoints instead of bundling them. README must cover installation, versions, commands, seeds, hyperparameters, hardware/runtime, figure/table regeneration, limitations, attribution and contribution boundaries.
- Keep paper out of public repository until marked. Repository link on page one must work without login from deadline until marks returned; identify matching final submission commit/tag.
- Acknowledge actual generative AI use in paper and README, including tool/version, publisher, URL and purpose; disclose actual agents/plugins/MCP servers used, their builders, sources and roles. Acknowledge collaboration if applicable. No fabricated citations or results. Required confirmation: “I confirm that the submitted work is my own and that every reported result comes from my own logged runs.”
- Resolve parameter-data provenance/licences and exact-release licence evidence; verify related literature and contribution before claiming novelty.

| Target | Date / status |
|---|---|
| Software setup and benchmark execution | Complete; EXP-R analysis pushed |
| Glucose pilot go/no-go | 9 Dec target missed; pilot not launched |
| Protocol freeze | 13 Dec 2026 |
| Experiment freeze | 3 Jan 2027 |
| Target submission | 8 Jan 2027 |
| Coursework deadline | 11 Jan 2027, exact time [VERIFY on Canvas] |

**Priority:** reference integration, observation/action design, metrics and pilot. Revised targets (not completed milestones): 10 Dec reference/interface/metrics; 11–12 Dec pilot and budget decision; 13 Dec protocol freeze if defensible. If pilot is not competent, do not force a freeze or claim successful learning. Cut optional dense sweeps, alternate observation variants and robustness extensions before core matched controls, independent repeats or reproducibility evidence.

## 8. Outstanding provenance and compliance

- Record actual latest Git commits for analysis, patient partition, adapter and scenario work; confirm latest changes are pushed. Archive original terminal outputs for all checks and failed attempts.
- Verify patient manifest generation seed and actual IDs, exact smoke commits, seed 101 remaining optional training-log fields and failed evaluation archive.
- Verify exact-release licence evidence, parameter-data academic-use and redistribution terms, clean lockfile reinstall and README regeneration commands. Do not redistribute parameter CSVs separately until resolved.
- Resolve final observation/action/reward specifications, pilot budget, rate matching and statistical inference before freeze. No test outcomes used for any selection.

No glucose PPO, ensemble or deferral result exists yet. No clinical effectiveness or population-shift robustness claim can be made.

### EXP-0 — Training-only action distribution audit (10 December 2026)

#### Objective

Establish the numerical operating scale of the inherited simulator and reference controller before selecting the learned action representation.

#### Inherited pump audit

Inspected the installed `InsulinPump` parameters and implementation and `T1DSimEnv.mini_step()`.

The Insulet pump has minimum and maximum values of 0 and 30 for both native action channels and increment parameters of 0.05.

The inherited implementation multiplies requested rates by 6000 before quantisation, then divides by 6000 before clipping. The effective implemented quantisation increment is approximately 8.3333e-6 U/min.

Basal and bolus channels are processed separately before summation. The selected action remains constant across the internal minute-level updates comprising each controller interval.

No inherited pump behaviour was modified.

#### Nominal basal audit

Script: `scripts/audit_action_scale.py`.

Queried the inherited reference immediately after reset for all six training adults using master episode seed 100000 and Gymnasium seed 42.

All six returned positive basal components and zero bolus.

| Statistic | Nominal rate (U/min) |
|---|---:|
| Minimum | 0.0169781574 |
| Maximum | 0.0287422287 |
| Mean | 0.0219039313 |
| Median | 0.0219741072 |

The inherited pump maximum was approximately 1365.24 times the median nominal reference basal rate.

#### Full-episode action distribution audit

Commit: `63aa687`.

Configuration: `configs/exp_0_action_audit.json`.

Script: `scripts/audit_reference_actions.py`.

Command: `python -m scripts.audit_reference_actions`.

Run ID: `20261210T152226547962Z`.

Design: six training adults crossed with five predetermined training scenario master seeds (100000–100004). Gymnasium reset seed 42. Inherited reference controller through the common native execution interface.

All 30 episodes reached the 1440-minute horizon. No physiological terminations occurred. Total recorded decisions: 14400.

Runtime: 246.9462532 seconds.

Positive applied bolus occurred in 102 decisions, corresponding to approximately 0.7083% of all decisions.

| Statistic | All applied total rates | Applied total rates during positive-bolus decisions |
|---|---:|---:|
| Count | 14400 | 102 |
| Minimum | 0.016975 | 0.1440666667 |
| Median | 0.022825 | 2.3083166667 |
| Mean | 0.0397887841 | 2.5467913399 |
| P90 | 0.0287416667 | 4.8844208333 |
| P95 | 0.0287416667 | 5.7173075000 |
| P99 | 0.0287416667 | 6.5483275833 |
| Maximum | 6.5522333333 | 6.5522333333 |

Rates are simulator quantities expressed in U/min.

Output directory:

`results/raw/EXP-0/action_audit/20261210T152226547962Z/`

Recorded artifacts: `steps.csv`, `episodes.csv`, `summary.json`, `provenance.json`.

#### Interpretation and limitations

Routine reference actions and meal-associated actions occupy substantially different numerical scales. Overall action percentiles obscure the infrequent larger actions.

The inherited maximum pump rate is not an appropriate default learned exploration bound merely because it is supported by the simulator.

The observed action distribution motivates deliberate learned-action scaling but does not establish optimal PPO action bounds.

The audit used training patients and training scenario seeds only. The sample is diagnostic rather than representative of the entire virtual population.

Zero physiological terminations do not establish absence of hypoglycaemia, competent glucose regulation or clinical safety.

Approximate measured audit throughput was 58.31 transitions per second. This is reference-controller execution throughput, not measured PPO training throughput.

No PPO training or held-out evaluation was performed.

### EXP-0 — Normalised action interface integration (10 December 2026)

#### Objective

Integrate the independently verified affine action mapper into the project-specific Gymnasium environment while preserving native reference execution and existing simulator regression properties.

#### Implementation

Modified:

- `src/envs/simglucose_env.py`
- `configs/glucose_env_dev.json`
- `tests/test_action_mapping.py`
- `tests/test_disturbance_pairing.py`
- `tests/test_simglucose_env.py`
- `tests/test_observation_history.py`

The environment now exposes a one-dimensional normalised continuous action space over [-1, 1].

The `ActionMapping` class converts normalised learned actions into native basal-only actions using configurable physical simulator bounds.

Configured learned bounds are validated against inherited pump limits. Invalid normalised actions are rejected before advancing the simulator.

The existing `step_native()` interface remains responsible for common simulator execution and observation-history updates.

Native reference actions bypass the learned action transformation.

The development configuration temporarily retains the inherited physical action bounds of 0–30 U/min for interface verification only. These are not adopted PPO pilot training bounds.

Existing regression tests were updated to preserve their original physical diagnostic actions under the changed numerical representation.

The disturbance-pairing test was adapted to use fixed native actions independently of learned action scaling.

Minor syntax and punctuation errors encountered during implementation were corrected before successful regression testing.

#### Verification

Command:

`python -m unittest discover -s tests -v`

Full regression suite: 61/61 tests passed in 31.739 seconds.

All 55 previous tests remained successful.

Six additional environment-integration tests passed:

- Environment action-space definition.
- Invalid configured bounds.
- Invalid normalised actions.
- Mapped native execution equivalence.
- Reference-controller bypass.
- Zero-delivery equivalence.

The disturbance-pairing regression reproduced 480 paired decisions, two nonzero meal intervals and 1440 matched simulated minutes.

#### Interpretation and limitations

The results establish that the normalised action interface integrates successfully with the existing environment under the tested conditions.

The affine transformation preserves ensemble averaging and proportionality between normalised action disagreement and requested physical action disagreement before inherited pump processing.

The environment-level execution equivalence tests currently focus on the lower endpoint. Nonzero interior-point equivalence should be tested after selection of the pilot action range.

The temporary inherited physical bounds are unsuitable as an uncritical default for PPO exploration. Pilot-specific bounds and exploration parameters remain to be established.

No glucose PPO training or held-out evaluation has been performed.

**Next:** Implement glucose outcome metrics, including early-termination accounting and missing-time sensitivity, and establish the config-driven PPO pilot.

### EXP-0 — Independent episode-level outcome metrics (10 December 2026)

#### Objective

Implement a controller-independent evaluation module that converts recorded simulator trajectories into consistent episode-level outcomes for subsequent PPO, reference-controller and deferral-system comparisons.

#### Implementation

New project-specific files:

- `src/eval/metrics.py`
- `tests/test_metrics.py`

Implemented `compute_episode_metrics()` as an independent numerical function accepting completed-interval simulated BG, rewards, applied insulin rates, sampling interval, planned horizon, termination flags and optional deferral indicators.

Implemented the following outcomes:

- TBR below 70 and 54 mg/dL.
- TIR between 70 and 180 mg/dL inclusive.
- TAR above 180 and 250 mg/dL.
- Mean, population standard deviation, coefficient of variation, minimum, maximum and final BG.
- Cumulative and mean step reward.
- Total applied insulin exposure and mean/maximum applied rates.
- Episode completion, physiological termination and missing duration.
- Extreme-case full-horizon sensitivity bounds for glucose-range metrics.
- Optional realised deferral frequency and changed-action accounting.

The implementation uses observed completed intervals as the denominator for standard glucose-range metrics. Missing-time sensitivity bounds use the planned episode horizon as their denominator.

Applied insulin exposure is calculated by integrating recorded rates over the sampling intervals.

Optional intervention metrics distinguish an observed zero deferral rate from unavailable or inapplicable intervention information.

Input validation rejects malformed trajectories, nonfinite values, inconsistent durations, invalid termination flags and misaligned intervention indicators.

#### Verification

Syntax compilation succeeded.

Targeted command:

`python -m unittest discover -s tests -p "test_metrics.py" -v`

Targeted suite: 21/21 tests passed in 0.018 seconds.

Full regression command:

`python -m unittest discover -s tests -v`

Full regression suite: 82/82 tests passed in 42.870 seconds.

All 61 previous tests remained successful.

The disturbance-pairing regression again reproduced 480 paired decisions, two nonzero meal intervals and 1440 matched simulated minutes.

#### Interpretation and limitations

The tests establish numerical correctness against synthetic trajectory fixtures, including threshold boundaries, early termination, complete-horizon equivalence of sensitivity bounds, insulin exposure and intervention accounting.

These are software verification results, not controller-performance results.

The metric implementation has not yet been exercised by the complete controller evaluation pipeline.

Glucose-range outcomes are based on recorded interval-averaged simulator BG rather than continuous within-interval measurements.

Missing-time sensitivity bounds do not reconstruct unobserved glucose trajectories and are not statistical confidence intervals.

Patient-equal aggregation, paired cohort comparisons, rate matching and statistical inference remain separate analysis tasks.

No glucose PPO training or held-out evaluation was performed during this milestone.

**Next:** Establish the provisional PPO pilot configuration, implement training and evaluation scripts, and obtain learning curves and validation-only baseline comparisons.

### EXP-0 — PPO pilot training infrastructure (10 December 2026)

Created `configs/exp_0_glucose_pilot.json` and `scripts/train_glucose.py` for configuration-driven training using the inherited Stable-Baselines3 PPO implementation.

The initial proposed pilot uses a CPU-based MLP actor and critic, each containing two hidden layers of 64 neurons, with a requested training budget of 100000 transitions.

The pilot configuration deliberately retains unresolved physical learned-action bounds and initial exploration parameters.

Syntax compilation, JSON validation and CLI argument registration succeeded.

An attempted launch using the unresolved configuration correctly raised `ValueError: Learned action maximum unresolved` before training began.

Inspected the installed PPO and ActorCriticPolicy constructor signatures and ActorCriticPolicy._build() implementation.

Confirmed support for configurable actor and critic architectures, activation functions and initial Gaussian log standard deviation.

The inherited orthogonal initialisation uses an actor output layer gain of 0.01, motivating explicit consideration of the physical action midpoint during pilot configuration.

No inherited SB3 implementation was modified.

No glucose PPO model was trained.

A provisional larger main-experiment design of five independently trained ensembles, each containing five PPO members, was proposed. Final ensemble size, replication count and per-member training budget remain subject to development performance and measured computational throughput.

### EXP-0 — Common rollout and validation evaluator (10 December 2026)

Implemented:

- `src/eval/rollout.py`
- `scripts/evaluate_glucose.py`
- `tests/test_rollout.py`

Created a shared native-action rollout interface supporting deterministic PPO predictions, independently seeded random actions, inherited reference control and zero-action diagnostics.

The common rollout implementation records completed simulator transitions and calculates outcomes using the independently verified episode metrics module.

The validation evaluator loads the saved resolved training environment configuration, checks patient and scenario manifest hashes, and restricts evaluation to the validation partition.

Syntax compilation and evaluator CLI registration succeeded.

Targeted rollout tests: 8/8 passed in 1.467 seconds.

Full regression suite: 90/90 passed in 36.124 seconds.

Disturbance pairing again reproduced 480 decisions, two nonzero meal intervals and 1440 matched simulated minutes.

The full training-to-validation pipeline has not yet been executed with a trained PPO checkpoint.

No glucose PPO training or held-out evaluation has been performed.

Next: resolve pilot action and exploration configuration, execute the first PPO training run and assess validation performance.

### Proposed main-experiment ensemble configuration

The original three-member ensemble design has been provisionally expanded to five independently trained PPO members per ensemble, with five independent ensemble replicates.

This gives a target of 25 independently trained PPO models.

The rationale is to improve the resolution of ensemble action disagreement while retaining independent replication across training initialisations.

All members will use the same frozen observation representation, action transformation, reward definition, PPO hyperparameters and training transition budget.

Within each replicate, the ensemble-only, disagreement-guided, random-deferral and observable-risk-deferral systems will reuse identical trained policy checkpoints.

The final ensemble configuration and training budget remain subject to development-only learning competence and computational feasibility.

No ensemble members will be selected or excluded based on held-out performance.

### EXP-0 — First glucose PPO development pilot

#### Experimental objective

Assess whether inherited SB3 PPO can learn competent simulated glucose regulation using the project-specific causal observation history and normalised continuous action interface.

The pilot is a development experiment and is not included in the final independent ensemble results.

#### Configuration

Configuration: `configs/exp_0_glucose_pilot.json`.

Training script: `scripts/train_glucose.py`.

Evaluation script: `scripts/evaluate_glucose.py`.

Training uses the six training adults and permitted training scenario master seeds.

Requested training budget: 100000 transitions.

Training seed: 101.

CPU execution with one PyTorch thread.

Separate actor and critic networks with two hidden layers of 64 neurons and Tanh activation.

Learning rate 0.0003, gamma 0.99, GAE lambda 0.95, rollout length 2048, batch size 64, ten optimisation epochs and PPO clipping parameter 0.2.

Initial Gaussian log standard deviation: -1.0.

The selected physical action bounds are recorded in the experiment configuration and constitute provisional simulator-specific development hyperparameters.

Validation compares trained PPO, initial PPO, random actions, inherited reference control and zero-action diagnostics across both validation adults and ten predetermined validation scenarios per patient.

No held-out patient or scenario outcomes will be accessed.

#### Planned outputs

- Initial and final PPO checkpoints.
- Intermediate checkpoints.
- Training episode records and learning curves.
- Resolved configuration and run provenance.
- Actual transition budget and runtime.
- Common validation episode outcomes.

#### Results

[PENDING RUN: EXP-0]

Training competence, validation performance and measured computational throughput remain unknown.

### EXP-0 — First glucose PPO training pilot completed

Run ID: `20261210T215710814380Z`

- Training seed: 101
- Requested transitions: 100000
- Actual transitions: 100352
- Training runtime: 974.325958499976 seconds
- Total runtime: 979.7983187999926 seconds
- Measured training throughput: 102.99633210480913 transitions/s
- Final checkpoint: `final_model.zip`

The first glucose PPO training run completed successfully. The actual transition count matches the expected rounding to 49 complete PPO rollout buffers of 2048 transitions.

Measured throughput was approximately 2.06 times the provisional computational planning estimate of 50 transitions/s.

Training completion establishes execution feasibility but does not establish learning competence or controller effectiveness.

Resolved action configuration: [VERIFY SAVED CONFIG]

Validation performance: [PENDING RUN: EXP-0]

Parallel training throughput: [PENDING]

Next: evaluate the trained checkpoint against the predetermined validation baselines before committing resources to main ensemble training.

### EXP-0 — Initial PPO validation completed

Training run: `20261210T215710814380Z`

Evaluation ID: `20261210T222859547285Z`

Validation consisted of two adults, ten scenarios per patient and five controller conditions.

- Episodes recorded: 100
- Simulator decisions: 44836
- Evaluation runtime: 378.52673429995775 seconds
- Evaluation throughput: approximately 118.45 decisions/s

Mean episode-level results:

| Controller | TIR (%) | TBR70 (%) | TBR54 (%) | Cumulative reward |
|---|---:|---:|---:|---:|
| PPO | 62.3958 | 35.6562 | 29.0000 | -14.6383 |
| Initial PPO | 62.3438 | 34.3333 | 27.0625 | -14.1345 |
| Random | 62.4688 | 33.8021 | 26.4375 | -14.2751 |
| Reference | 95.1979 | 0.1771 | 0.0000 | 1.6190 |
| Zero | 24.4713 | 0.0000 | 0.0000 | -75.9126 |

The trained PPO did not demonstrate convincing beneficial learning relative to its initial checkpoint or random baseline.

Substantial patient-dependent performance differences were observed. PPO achieved 29.3333% TIR on adult#004 and 95.4583% on adult#005, despite similar mean applied simulator actions.

All nonzero controller episodes reached the full horizon. Ten of twenty zero-action episodes terminated physiologically.

The results suggest limited state-dependent policy adaptation. Insufficient training duration, action representation and reward formulation remain possible explanations.

Decision: do not initiate main ensemble training. Conduct a controlled 500000-transition development run with otherwise unchanged hyperparameters.

No held-out evaluation has been performed.

Longer-budget pilot results: [PENDING RUN: EXP-0]

### EXP-0 — Longer-budget PPO validation (11 December 2026)

Training run: `20261210T224031983835Z`

Evaluation ID: `20261211T000523802562Z`

Requested training budget: 500000 transitions.

Actual training transitions and training runtime: [VERIFY TRAINING SUMMARY]

Validation:

- Patients: 2
- Episodes: 100
- Simulator decisions: 44836
- Runtime: 397.5764533999609 seconds
- Evaluation throughput: approximately 112.77 decisions/s

Comparison against the original 100000-transition PPO pilot:

| Metric | 100k PPO | 500k PPO |
|---|---:|---:|
| TIR (%) | 62.3958 | 61.6354 |
| TBR70 (%) | 35.6563 | 30.9271 |
| TBR54 (%) | 29.0000 | 22.8125 |
| TAR180 (%) | 1.9479 | 7.4375 |
| Mean cumulative reward | -14.6383 | -13.2986 |

Increasing the requested training budget fivefold reduced hypoglycaemic exposure but increased hyperglycaemic exposure. Overall time in range decreased by approximately 0.76 percentage points.

Patient-level heterogeneity persisted. Time in range improved from 29.3333% to 38.1458% for adult#004 but deteriorated from 95.4583% to 85.1250% for adult#005.

Mean applied actions remained similar between the two validation patients, suggesting limited state-dependent adaptation. This interpretation requires confirmation from step-level trajectories.

Several matched episodes exhibited identical cumulative rewards despite different glucose outcomes, motivating investigation of the inherited risk-difference reward.

All trained PPO validation episodes reached the full horizon.

Decision: defer main ensemble training and investigate reward formulation through a controlled development-only comparison.

The reward mechanism is a candidate explanation, not an established causal diagnosis.

No held-out patients or scenarios were evaluated.

### EXP-0 — Reward implementation verification (11 December 2026)

Longer-budget training run: `20261210T224031983835Z`

- Requested transitions: 500000
- Actual transitions: 501760
- Training seed: 101
- Training runtime: 4729.031480900012 seconds
- Total runtime: 4730.915803099982 seconds
- Training throughput: 106.10206382142901 transitions/s
- Learned action bounds: 0.0–0.1 U/min in the simulator
- Reward: inherited_risk_diff

Inspected the installed SimGlucose risk_diff implementation using Python inspect.getsource.

Verified that the function calculates the difference between the risk indices of the two most recent glucose measurements, rather than averaging risk across the preceding hour.

The undiscounted cumulative risk-difference objective telescopes to the difference between initial and final risk, subject to initial reward handling.

This motivates investigation of a direct negative-risk objective.

Proposed controlled development experiment:

- Configuration: configs/exp_0_glucose_negative_risk.json
- Requested training transitions: 250000
- Training seed: 101
- Reward: negative_risk
- Reward source: observed CGM
- All other learning-related hyperparameters retained from the initial 100000-transition pilot, subject to saved configuration verification.

The inherited reward remains available and inherited SimGlucose source code is unchanged.

Comparisons between reward formulations will use common glucose outcome metrics and episode completion, rather than directly comparing cumulative reward magnitudes.

Premature termination is a potential confound under a cumulative negative-risk objective.

Regression verification: [PENDING]

Negative-risk training and validation results: [PENDING RUN: EXP-0]

No held-out evaluation has been performed.

### EXP-0 — Negative-risk PPO development pilot (11 December 2026)

Training run: `20261211T010537510107Z`

Evaluation ID: `20261211T020544768431Z`

Training:

- Training seed: 101
- Requested transitions: 250000
- Actual transitions: 251904
- Training runtime: 3140.8092954999884 seconds
- Total runtime: 3145.0218796000117 seconds
- Training throughput: 80.20353237011774 transitions/s

Validation:

- Patients: 2
- Episodes: 100
- Decisions: 44836
- Runtime: 404.15336839994416 seconds
- Trained PPO full-horizon episodes: 20/20

The negative-risk PPO policy exhibited improved time in range and reduced hypoglycaemic exposure relative to the previous inherited-reward development pilots.

Patient-level heterogeneity persisted, although mean applied simulator actions exhibited substantially greater differentiation between the two validation patients than in previous PPO runs.

These observations are consistent with improved state-dependent learning but do not establish the temporal responsiveness of the controller.

The experiment used 250000 requested training transitions rather than the originally proposed 100000. Consequently, the independent causal effect of reward formulation cannot be established from comparisons with the previous training budgets.

Cumulative rewards are not directly comparable across different reward definitions.

Decision: provisionally retain the negative-risk reward and evaluate a longer development budget of 1000000 transitions while holding other learning-related hyperparameters constant.

Main ensemble training remains pending confirmation of sufficient baseline competence.

No held-out patients or scenarios were evaluated.

### EXP-0 — Negative-risk pilot aggregate and optimisation verification

Training run: `20261211T010537510107Z`

Evaluation ID: `20261211T020544768431Z`

Recomputed validation aggregates directly from episodes.csv using pandas groupby and mean operations.

| Controller | TIR (%) | TBR70 (%) | TBR54 (%) | TAR180 (%) | Mean cumulative reward |
|---|---:|---:|---:|---:|---:|
| PPO | 68.9167 | 28.1562 | 20.6146 | 2.9271 | -4583.3934 |
| Initial PPO | 62.3438 | 34.3333 | 27.0625 | 3.3229 | -5521.6450 |
| Random | 62.4688 | 33.8021 | 26.4375 | 3.7292 | -5442.6076 |
| Reference | 95.1979 | 0.1771 | 0.0000 | 4.6250 | -1234.9767 |
| Zero | 24.4713 | 0.0000 | 0.0000 | 75.5287 | -11630.8978 |

These programmatically computed values supersede previous manually calculated approximations.

Patient-level PPO results:

| Patient | TIR (%) | TBR70 (%) | TBR54 (%) | Mean action (U/min) |
|---|---:|---:|---:|---:|
| adult#004 | 43.4167 | 56.3125 | 41.2292 | 0.0420 |
| adult#005 | 94.4167 | 0.0000 | 0.0000 | 0.0511 |

Training monitor inspection:

- Recorded completed episodes: 524
- Episodes shorter than 480 decisions: 0
- Mean episode length: 480
- Episode length SD: 0

No premature termination was observed in recorded training episodes. Nevertheless, the negative-risk objective theoretically permits premature termination to avoid future negative rewards.

Inspected PPO optimisation diagnostics from logs/progress.csv.

Critic explained variance remained approximately zero during the first 100000 transitions before increasing to 0.53152 at the sampled logging point of 247808 transitions.

Sampled value losses ranged from approximately 3517 to 82829.

Approximate KL divergence and clipping fraction were nonzero, demonstrating continuing policy updates. Gaussian exploration standard deviation declined to 0.308679.

The diagnostics support initially weak critic learning and motivate reward scaling. They do not establish that joint gradient clipping caused inadequate actor learning.

Proposed development changes:

1. Introduce a bounded, scaled negative-risk reward.
2. Correct the premature termination incentive using a discount-consistent missing-horizon penalty.
3. Investigate training-audit-informed actor initialisation through a controlled comparison.

These remain proposed modifications and have not yet been implemented or evaluated.

No held-out evaluation was performed.

### EXP-0 — Corrected reward implementation and regression verification (11 December 2026)

Implemented a separate project-side reward module in `src/envs/rewards.py`, retaining the inherited SimGlucose risk index.

Added the configurable `negative_risk_terminal` reward mode to the environment adapter.

The new reward bounds the normal per-decision risk cost to [0,1], using a configurable scaling constant. Physiological termination assigns the maximum cost to the terminal transition and consolidates the discounted maximum costs of the remaining horizon into that transition.

Normal horizon truncation does not receive this penalty.

The original `inherited_risk_diff` and `negative_risk` reward modes remain available.

Verification:

- Mathematical reward tests: 16/16 passed in 0.005 seconds.
- Simulator reward integration tests: 3/3 passed in 0.217 seconds.
- Complete regression suite: 109/109 passed in 83.668 seconds.
- Python compilation: passed.
- Git diff whitespace validation: passed.
- Paired disturbance verification: 480 decisions, two nonzero meal intervals, 1440 simulated minutes.

The mathematical tests verified equivalence between the consolidated termination penalty and a hypothetical absorbing maximum-cost state under the specified discounted finite-horizon objective.

Integration tests verified ordinary transitions, normal horizon truncation and forced physiological termination.

The proposed reward scale is 100, with discount factor 0.99. These are development choices rather than established optimal hyperparameters.

Configuration audit:

The original negative-risk pilot configuration was modified locally from 100000 to 250000 requested transitions. This explains the observed training budget of run `20261211T010537510107Z`. The saved run configuration and actual training summary remain the authoritative records.

Prepared matched-budget development experiments A and B using 250000 requested transitions. Their intended learning-related difference is actor output bias initialisation.

Actor initialisation execution and reward/PPO discount consistency verification: [PENDING]

Training and validation of experiments A and B: [PENDING RUN: EXP-0]

No held-out evaluation performed. Inherited simulator and PPO source code remain unchanged.

### EXP-0 — Extended negative-risk PPO training completed (11 December 2026)

Training run: `20261211T105820225576Z`

- Training seed: 101
- Requested transitions: 2000000
- Actual transitions: 2000896
- Training runtime: 23648.525096700003 seconds
- Total runtime: 23650.5385442 seconds
- Training throughput: 84.6097586136233 transitions/s
- Final checkpoint: `final_model.zip`

The extended development experiment completed successfully.

The intended objective remains the original unscaled negative-risk reward, subject to saved configuration verification. The corrected bounded-risk reward and termination penalty were developed separately.

Training termination audit: [PENDING]

Optimisation diagnostics: [PENDING]

Final checkpoint validation: [PENDING RUN: EXP-0]

Intermediate checkpoint evaluation: [PENDING]

Training completion alone does not establish policy competence. No held-out evaluation has been performed.

### EXP-0 — Extended PPO training and corrected reward development experiments (11 December 2026)

#### Objective

Investigate whether extended training, reward scaling, physiological termination correction and training-informed actor initialisation improve the competence of the learned PPO baseline before independent ensemble training.

All experiments remain restricted to the adult training and validation partitions.

#### 1. Extended negative-risk PPO training

Training run: `20261211T105820225576Z`

Evaluation ID: `20261211T195935089033Z`

Training configuration and execution:

- Training seed: 101
- Requested transitions: 2000000
- Actual transitions: 2000896
- Training runtime: 23648.525096700003 seconds
- Total runtime: 23650.5385442 seconds
- Training throughput: 84.6097586136233 transitions/s
- Final checkpoint: `final_model.zip`

Validation:

- Validation patients: 2
- Evaluation episodes: 100
- Evaluation decisions: 44836
- Evaluation runtime: 509.827941800002 seconds
- Trained PPO full-horizon episodes: 20/20

The extended experiment retained the original unscaled negative-risk objective.

PPO validation outcomes, recalculated programmatically from the episode-level CSV:

| Metric | 250k negative risk | 2M negative risk |
|---|---:|---:|
| TIR (%) | 68.9167 | 69.3854 |
| TBR70 (%) | 28.1562 | 24.7500 |
| TBR54 (%) | 20.6146 | 15.8333 |
| TAR180 (%) | 2.9271 | 5.8646 |
| Mean cumulative reward | -4583.3934 | -4147.4976 |
| Completion (%) | 100.0000 | 100.0000 |

Patient-level outcomes:

| Patient | TIR (%) | TBR70 (%) | TBR54 (%) | TAR180 (%) | Mean applied action (U/min) |
|---|---:|---:|---:|---:|---:|
| adult#004 | 44.7083 | 46.1042 | 31.6667 | 9.1875 | 0.035458 |
| adult#005 | 94.0625 | 3.3958 | 0.0000 | 2.5417 | 0.055704 |

Increasing the training budget from 250000 to 2000000 requested transitions reduced pooled TBR70 by approximately 3.41 percentage points and TBR54 by 4.78 percentage points.

However, TIR increased by only approximately 0.47 percentage points, while TAR180 increased by approximately 2.94 percentage points.

The extended policy demonstrated greater differentiation of mean applied actions between validation patients, but this does not establish that it explicitly inferred physiological patient parameters.

Several validation episodes reached the configured upper learned-action boundary.

Performance remained substantially inferior to the reference controller, particularly on adult#004.

#### 2. Extended training termination audit

Inspected the training monitor CSV.

- Recorded completed training episodes: 4168
- Episodes shorter than 480 decisions: 1
- Mean episode length: 479.986564
- Episode length SD: 0.867409
- Minimum episode length: 424
- Maximum episode length: 480
- Premature termination frequency: approximately 0.024%
- Missing decisions in shortened episode: 56
- Missing simulated minutes: 168

One premature termination was observed during training.

This confirms that premature termination is a possible outcome under the uncorrected negative-risk objective. It does not demonstrate that the policy deliberately exploited the termination incentive.

The specific training patient, scenario and physiological termination cause remain [VERIFY].

#### 3. Extended PPO optimisation diagnostics

Inspected sampled rows from `logs/progress.csv`.

| Logged transitions | Mean episode return | Value loss | Explained variance | Gaussian SD | Approximate KL | Clip fraction |
|---:|---:|---:|---:|---:|---:|---:|
| 104448 | -2888.932359 | 9274.529796 | 0.000000 | 0.383223 | 0.003287 | 0.034277 |
| 206848 | -4177.775416 | 23128.090314 | 0.407487 | 0.331966 | 0.005157 | 0.021240 |
| 514048 | -2948.569699 | 19525.159731 | 0.701080 | 0.281178 | 0.001751 | 0.008252 |
| 1026048 | -2642.399235 | 9913.349051 | 0.710701 | 0.202362 | 0.002955 | 0.021240 |
| 1538048 | -2494.402392 | 9252.586126 | 0.765911 | 0.152760 | 0.001580 | 0.026172 |
| 1947648 | -2871.131171 | 18330.937759 | 0.810896 | 0.126659 | 0.005870 | 0.034180 |
| 2000896 | -2799.997671 | 16798.677313 | 0.709010 | 0.123325 | 0.006494 | 0.035254 |

The critic demonstrated substantial improvement in explained variance compared with the early training stages.

Gaussian exploration standard deviation declined progressively. Approximate KL divergence and clipping fraction remained nonzero, indicating continuing policy updates.

Mean training episode return remained variable rather than improving monotonically.

These diagnostics do not support the hypothesis that the actor was completely frozen. They also do not establish that joint gradient clipping caused inadequate actor learning.

#### 4. Corrected reward implementation

Implemented the project-side `negative_risk_terminal` reward mode.

The reward scales the inherited glucose risk index by 100 and caps the resulting ordinary per-decision cost at 1.

Physiological termination assigns a maximum cost to the terminal transition and incorporates the discounted maximum costs of all missing future decisions.

The proposed correction uses discount factor 0.99, matching the intended PPO configuration.

Normal horizon truncation does not receive the physiological termination penalty.

Implementation files:

- `src/envs/rewards.py`
- `src/envs/simglucose_env.py`
- `tests/test_rewards.py`
- `tests/test_reward_integration.py`

Verified mathematical and environment integration tests:

- Mathematical reward tests: 16/16 passed in 0.005 seconds.
- Reward integration tests: 3/3 passed in 0.217 seconds.
- Full regression suite: 109/109 passed in 83.668 seconds.
- Python compilation and Git whitespace checks passed.

The mathematical tests established equivalence to a maximum-cost absorbing state under the specified discounted finite-horizon objective.

The implementation does not establish that the corrected reward will improve PPO optimisation. The finite-horizon interpretation must also be distinguished from SB3's treatment of time-limit truncation.

Inherited PPO and SimGlucose source code remain unchanged.

#### 5. Matched-budget corrected reward experiments

Two development experiments were conducted using the same requested training budget and seed.

Run A retained the original actor initialisation.

Run B was intended to initialise the actor output bias using the training-only nominal basal audit, corresponding to a simulator action prior of 0.022 U/min.

Both experiments were intended to use:

- Reward: `negative_risk_terminal`
- Risk scale: 100
- Reward discount factor: 0.99
- Learned simulator action bounds: 0.0–0.1 U/min
- Training seed: 101
- Requested transitions: 250000
- Actual transitions: 251904

Exact equality of all remaining saved learning-related configuration fields and the recorded actor output biases remains [VERIFY].

Both runs reported the same timestamp-based training run identifier. Their separate output directories and evaluation identifiers distinguish the experiments.

Run A:

- Training directory: `results/raw/EXP-0/reward_terminal_A/20261211T194825882625Z`
- Evaluation ID: `20261211T204857687731Z`
- Training runtime: 2881.6852239 seconds
- Total runtime: 2885.318371399997 seconds
- Training throughput: 87.4155157234972 transitions/s
- Final checkpoint: `final_model.zip`
- Evaluation runtime: 406.3954717000015 seconds

Run B:

- Training directory: `results/raw/EXP-0/reward_terminal_B/20261211T194825882625Z`
- Evaluation ID: `20261211T205738268931Z`
- Training runtime: 2873.6077178999985 seconds
- Total runtime: 2877.243402800006 seconds
- Training throughput: 87.66123449309522 transitions/s
- Final checkpoint: `final_model.zip`
- Evaluation runtime: 490.85643719999644 seconds

Both evaluations used:

- Partition: validation
- Validation patients: 2
- Episodes: 100
- Decisions: 44836
- Five controller conditions
- Ten scenarios per patient per condition

#### 6. Run A validation results

Aggregates obtained directly from the local pandas analysis of the saved episode CSV.

| Controller | TIR (%) | TBR70 (%) | TBR54 (%) | TAR180 (%) | Mean action (U/min) | Mean cumulative reward | Completion (%) | Termination fraction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial PPO | 62.3438 | 34.3333 | 27.0625 | 3.3229 | 0.0502 | -55.2164 | 100.0000 | 0.0 |
| PPO | 63.4583 | 28.9688 | 20.2500 | 7.5729 | 0.0439 | -46.9130 | 100.0000 | 0.0 |
| Random | 62.4688 | 33.8021 | 26.4375 | 3.7292 | 0.0498 | -54.4261 | 100.0000 | 0.0 |
| Reference | 95.1979 | 0.1771 | 0.0000 | 4.6250 | 0.0366 | -12.3498 | 100.0000 | 0.0 |
| Zero | 24.4713 | 0.0000 | 0.0000 | 75.5287 | 0.0000 | -163.7454 | 67.0417 | 0.5 |

Patient-level trained PPO outcomes:

| Patient | TIR (%) | TBR70 (%) | TBR54 (%) | TAR180 (%) | Mean action (U/min) | Mean cumulative reward |
|---|---:|---:|---:|---:|---:|---:|
| adult#004 | 41.8333 | 57.9375 | 40.5000 | 0.2292 | 0.0421 | -75.8653 |
| adult#005 | 85.0833 | 0.0000 | 0.0000 | 14.9167 | 0.0456 | -17.9607 |

All 20 trained PPO validation episodes completed the full horizon.

Run A improved pooled TIR and hypoglycaemia metrics relative to its initial checkpoint and the random policy.

However, performance remained inferior to the earlier 250k unscaled negative-risk policy in overall TIR.

#### 7. Run B validation results

| Controller | TIR (%) | TBR70 (%) | TBR54 (%) | TAR180 (%) | Mean action (U/min) | Mean cumulative reward | Completion (%) | Termination fraction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial PPO | 52.8125 | 0.0000 | 0.0000 | 47.1875 | 0.0222 | -54.9281 | 100.0000 | 0.0 |
| PPO | 61.5208 | 25.4792 | 17.6458 | 13.0000 | 0.0409 | -45.4079 | 100.0000 | 0.0 |
| Random | 62.4688 | 33.8021 | 26.4375 | 3.7292 | 0.0498 | -54.4261 | 100.0000 | 0.0 |
| Reference | 95.1979 | 0.1771 | 0.0000 | 4.6250 | 0.0366 | -12.3498 | 100.0000 | 0.0 |
| Zero | 24.4713 | 0.0000 | 0.0000 | 75.5287 | 0.0000 | -163.7454 | 67.0417 | 0.5 |

Patient-level trained PPO outcomes:

| Patient | TIR (%) | TBR70 (%) | TBR54 (%) | TAR180 (%) | Mean action (U/min) | Mean cumulative reward |
|---|---:|---:|---:|---:|---:|---:|
| adult#004 | 48.7083 | 50.9583 | 35.2917 | 0.3333 | 0.0401 | -67.0698 |
| adult#005 | 74.3333 | 0.0000 | 0.0000 | 25.6667 | 0.0416 | -23.7459 |

Patient-level initial PPO outcomes:

| Patient | TIR (%) | TBR70 (%) | TBR54 (%) | TAR180 (%) | Mean action (U/min) | Mean cumulative reward |
|---|---:|---:|---:|---:|---:|---:|
| adult#004 | 68.1250 | 0.0000 | 0.0000 | 31.8750 | 0.0222 | -36.7862 |
| adult#005 | 37.5000 | 0.0000 | 0.0000 | 62.5000 | 0.0222 | -73.0699 |

All 20 trained PPO validation episodes completed the full horizon.

The initial policy delivered approximately 0.0222 U/min on both validation patients, consistent with the intended recentred actor initialisation.

Following training, pooled TIR increased and mean cumulative reward improved relative to the initial checkpoint.

However, training introduced substantial hypoglycaemic exposure on adult#004. Its TIR declined from 68.1250% to 48.7083%, while TBR70 increased from 0% to 50.9583%.

The initial policy's absence of hypoglycaemia was accompanied by substantial hyperglycaemia and does not establish adequate overall regulation.

#### 8. Controlled A/B comparison

| Metric | Run A | Run B | B minus A |
|---|---:|---:|---:|
| TIR (%) | 63.4583 | 61.5208 | -1.9375 pp |
| TBR70 (%) | 28.9688 | 25.4792 | -3.4896 pp |
| TBR54 (%) | 20.2500 | 17.6458 | -2.6042 pp |
| TAR180 (%) | 7.5729 | 13.0000 | +5.4271 pp |
| Mean cumulative reward | -46.9130 | -45.4079 | +1.5051 |
| Completion (%) | 100.0000 | 100.0000 | 0.0000 pp |

Run B reduced pooled hypoglycaemic exposure relative to Run A, at the expense of increased hyperglycaemic exposure and reduced overall time in range.

Both experiments obtained better pooled cumulative reward than their respective initial checkpoints under the corrected reward objective.

Run B obtained better mean cumulative reward than Run A despite achieving worse overall TIR.

The initialisation modification therefore did not demonstrate an unambiguous improvement in glucose regulation.

The A/B comparison is consistent with the intended isolated initialisation experiment, subject to verification of the saved configurations and initial actor parameters.

#### 9. Consolidated PPO development outcomes

| Development condition | Requested transitions | TIR (%) | TBR70 (%) | TBR54 (%) | TAR180 (%) |
|---|---:|---:|---:|---:|---:|
| Inherited risk difference | 100000 | 62.3958 | 35.6562 | 29.0000 | 1.9479 |
| Inherited risk difference | 500000 | 61.6354 | 30.9271 | 22.8125 | 7.4375 |
| Negative risk | 250000 | 68.9167 | 28.1562 | 20.6146 | 2.9271 |
| Negative risk | 2000000 | 69.3854 | 24.7500 | 15.8333 | 5.8646 |
| Corrected reward A | 250000 | 63.4583 | 28.9688 | 20.2500 | 7.5729 |
| Corrected reward B | 250000 | 61.5208 | 25.4792 | 17.6458 | 13.0000 |
| Reference controller | Not applicable | 95.1979 | 0.1771 | 0.0000 | 4.6250 |

Historical inherited-reward and 250k negative-risk aggregates are carried forward from earlier development records.

All trained PPO conditions in this comparison completed their 20 validation episodes.

The corrected reward experiments did not improve overall glucose regulation relative to the earlier unscaled negative-risk policy at the same training budget.

The 2M negative-risk policy achieved the highest TIR and lowest TBR70 and TBR54 among the evaluated trained PPO final checkpoints.

Nevertheless, the 2M policy remained substantially inferior to the reference controller and failed the proposed development competence criteria.

#### 10. Development go/no-go assessment

Previously proposed development criteria:

- Pooled validation TBR70 no greater than 10%.
- Neither validation patient with TBR70 greater than 20%.
- No premature validation terminations.
- Patient-level TIR improvement over both initial and random policies.
- Patient-level TBR70 improvement over both initial and random policies.

| Criterion | 2M negative risk | Run A | Run B |
|---|---|---|---|
| Pooled TBR70 ≤10% | Fail | Fail | Fail |
| Individual TBR70 ≤20% | Fail | Fail | Fail |
| No validation terminations | Pass | Pass | Pass |
| Patient-level TIR improvement | Pass | Fail | Fail |
| Patient-level TBR70 improvement | Fail | Pass | Fail |

None of the evaluated trained policies met all proposed development criteria.

These thresholds represent internal simulator-development targets, not validated clinical safety standards.

#### 11. Limitations and outstanding verification

- All development comparisons use a single training seed.
- Validation uses only two adult virtual patients.
- Repeated development decisions on the same validation set introduce a risk of validation overfitting.
- The inherited-reward and negative-risk comparisons do not consistently use matched training budgets.
- Reward scaling and physiological termination correction were introduced together. Their independent effects cannot be isolated.
- Cumulative reward values cannot be directly compared across different reward formulations.
- A/B training termination audits remain [PENDING].
- A/B saved configuration equality and actual actor output biases remain [VERIFY].
- Exact provenance of the duplicate timestamp-based training run identifiers remains [VERIFY].
- Intermediate checkpoints from the 2M run have not been evaluated.
- The reference controller has access to additional patient and meal information and a different native action interface. Its performance should not be interpreted as an information-matched learned baseline comparison.
- The absence of validation terminations does not establish satisfactory glucose regulation.
- Zero-action range percentages are affected by premature termination and must be interpreted alongside episode completion and missing-horizon sensitivity bounds.
- Simulator findings do not establish clinical effectiveness or safety.

#### 12. Development decision

Do not extend the original unscaled negative-risk training budget further without a specific experimental justification.

Retain all completed runs, saved configurations, provenance files, checkpoints and raw episode-level results.

The corrected reward implementation remains available as a tested alternative, although its evaluated 250k policies did not demonstrate clear performance superiority.

Final baseline configuration selection remains unresolved.

The next development decision should follow verification of the A/B configurations, training termination records and optimisation diagnostics.

Prioritise implementation of ensemble prediction, uncertainty-guided deferral, matched-rate comparators and associated verification tests rather than beginning an unrestricted further hyperparameter search.

No held-out patient or scenario evaluation has been performed.

No main ensemble training has been completed.
### EXP-0 — Corrected reward A/B configuration and training verification (11 December 2026)

Inspected saved `initial_policy.json` and `experiment_config.json` files for both corrected reward development experiments.

The saved experiment configurations differ only in:

- `run_name`
- `training.policy.initial_action_rate`
- `output_directory`

The learning-related configuration difference is therefore restricted to the intended actor initialisation parameter.

Recorded initial policy diagnostics:

| Parameter | Run A | Run B |
|---|---:|---:|
| Normalised mean | 0.0007625846192240715 | -0.5592374205589294 |
| Normalised SD | 0.3678794503211975 | 0.3678794503211975 |
| Deterministic action | 0.0007625846192240715 | -0.5592374205589294 |
| Initial action rate | null | 0.022 |
| Actor output bias | 0.0 | -0.5600000023841858 |

The actor initialisation modification was applied successfully. Both policies retained identical initial Gaussian standard deviations.

Training monitor audit:

| Metric | Run A | Run B |
|---|---:|---:|
| Recorded completed episodes | 524 | 526 |
| Episodes shorter than 480 decisions | 0 | 8 |
| Short-episode frequency (%) | 0.0000 | 1.5209 |
| Mean episode length | 480.0 | 478.6596958174905 |

Run B experienced eight shortened training episodes, whereas Run A experienced none.

The occurrence of premature termination under the corrected reward does not establish reward exploitation or failure of the mathematical correction.

The actor initialisation experiment reduced some validation hypoglycaemia metrics relative to Run A but worsened overall TIR and increased hyperglycaemic exposure.

Neither corrected reward experiment met all proposed baseline competence criteria.

The baseline development experiments demonstrate that PPO can learn beneficial glucose-control behaviour relative to initial and random policies, but also reveal substantial residual regulation deficiencies and patient-dependent performance.

The development competence targets remain unmet. Any decision to proceed with a weaker learned baseline must be explicitly justified and recorded as a protocol deviation rather than presented as successful satisfaction of the original criteria.

The primary research question remains whether policy disagreement provides useful information for allocating reference-controller interventions at comparable deferral rates.

Final learned baseline configuration: [PENDING]

No held-out evaluation performed.

### EXP-0-ID — Planned within-training-population diagnostic

Following the completed PPO development experiments, the original baseline competence criteria remain unmet on the two validation adults.

It is currently unclear whether the observed deficiencies primarily reflect poor generalisation to unseen virtual patients or broader limitations of the learned controller.

A within-training-population diagnostic is therefore planned using three existing frozen checkpoints:

- Negative-risk PPO, 250000 requested transitions.
- Negative-risk PPO, 2000000 requested transitions.
- Corrected-reward PPO A, 250000 requested transitions.

No additional model training will be performed for this diagnostic.

All six training adults will be evaluated using ten shared scenario master seeds selected deterministically from the training scenario bank.

The selection rule excludes every master seed appearing in the three checkpoints' completed-episode training monitor records and selects the first ten remaining seeds in ascending order.

This selection uses provenance only, not glucose outcomes.

The scenarios remain part of the development training bank. Absence from completed-episode monitor records does not guarantee complete scenario exposure disjointness because unfinished training episodes and diagnostic resets may not have been logged.

The experiment will therefore be described as a within-training-population development diagnostic, not an independent held-out evaluation.

Evaluation will use the existing deterministic PPO, initial PPO, random, reference and zero-action controller interfaces.

Primary diagnostic metrics are patient-level and pooled TBR70, TBR54, TIR, TAR180, episode completion and termination frequency.

Interpretation rule:

- Adequate training-population performance with materially weaker validation performance would support a cross-patient generalisation limitation.
- Poor performance on both populations would indicate broader learned-controller deficiencies without uniquely identifying their cause.
- Training-population TBR70 of 10% or less pooled, with no individual patient exceeding 20%, will be used as a provisional competence diagnostic alongside TIR, initial-policy comparisons and episode completion.

Corrected-reward Run A remains the provisional main-study configuration because it incorporates the tested termination correction and retains standard actor initialisation.

No formal ensemble training will begin until the final learned-policy configuration is frozen.

If the diagnostic supports broader controller deficiencies, at most one additional bounded observation-representation development round will be considered, with matched training budgets and seeds.

The absolute proposed cutoff for baseline development is 15 December 2026. Any departure from the original protocol freeze date will be documented.

Diagnostic results: [PENDING RUN: EXP-0-ID]

No held-out patients or test scenarios will be accessed.
### EXP-0-ID — Patient-level diagnostic and persistent controller failure

Inspected patient-level aggregates from `results/processed/EXP-0-ID/patient_means.csv`.

Corrected-reward Run A:

| Patient | TIR (%) | TBR70 (%) | TBR54 (%) | TAR180 (%) | TAR250 (%) | Mean applied action (U/min) |
|---|---:|---:|---:|---:|---:|---:|
| adult#001 | 96.7917 | 2.0417 | 0.0000 | 1.1667 | 0.0000 | 0.0444 |
| adult#002 | 95.0417 | 0.7500 | 0.0000 | 4.2083 | 0.0000 | 0.0446 |
| adult#006 | 66.1042 | 7.4583 | 0.0000 | 26.4375 | 5.8125 | 0.0449 |
| adult#007 | 46.4167 | 53.5833 | 34.4375 | 0.0000 | 0.0000 | 0.0420 |
| adult#009 | 72.3750 | 0.0000 | 0.0000 | 27.6250 | 4.6667 | 0.0457 |
| adult#010 | 73.1875 | 0.0000 | 0.0000 | 26.8125 | 2.5208 | 0.0455 |

Patient-level TBR70 comparison:

| Patient | Negative risk 250k (%) | Negative risk 2M (%) | Corrected A (%) |
|---|---:|---:|---:|
| adult#001 | 5.2292 | 11.2708 | 2.0417 |
| adult#002 | 3.8958 | 7.5417 | 0.7500 |
| adult#006 | 17.7292 | 25.5417 | 7.4583 |
| adult#007 | 48.5417 | 39.3542 | 53.5833 |
| adult#009 | 1.1042 | 6.6250 | 0.0000 |
| adult#010 | 2.1042 | 9.3750 | 0.0000 |

No physiological terminations were recorded for any trained PPO condition in the submitted patient-level diagnostic aggregates.

Five of six training patients met the proposed individual TBR70 development threshold of 20% under corrected-reward Run A.

Adult#007 failed this threshold substantially, despite belonging to the training population.

Approximately 84% of Run A's observed diagnostic hypoglycaemic exposure and all observed TBR54 exposure occurred on adult#007.

A descriptive calculation excluding adult#007 yielded approximately 2.05% TBR70 and 80.70% TIR across the remaining five patients. This calculation is provided solely to characterise concentration of failure. Adult#007 remains included in all primary analyses and training configurations.

The persistent poor performance on adult#007 across all three evaluated checkpoints demonstrates that controller limitations are not restricted to unseen validation patients.

The results are consistent with insufficient adaptation to heterogeneous virtual-patient dynamics, but do not establish the underlying mechanism.

Extended negative-risk training reduced TBR70 on adult#007 relative to the shorter-budget negative-risk policy, while increasing TBR70 on all other training patients.

Corrected-reward Run A remains the preferred provisional baseline.

A final bounded observation-representation experiment is proposed to investigate whether longer temporal context, revised action-history scaling and observable clock features improve controller performance.

The original development competence thresholds remain unmet and have not been retrospectively adjusted.

Observation-v2 implementation and experimental protocol: [PENDING]

Final baseline freeze: [PENDING]

Diagnostic evaluation identifiers and complete episode-count audit: [PENDING]

No held-out evaluation performed.
### EXP-0-ID — Final diagnostic provenance and EXP-0-OBS experimental plan (12 December 2026)

Completed the within-training-population diagnostic episode-count audit.

| Model | Evaluation ID | Episodes |
|---|---|---:|
| Corrected reward A | 20261211T222129238710Z | 300 |
| Negative risk 250k | 20261211T215848661721Z | 300 |
| Negative risk 2M | 20261211T222119065184Z | 300 |

Total evaluation episodes: 900.

Total simulator decisions: 405636.

Each model/controller combination contained 60 episodes.

The corrected-reward PPO reduced patient-level TBR70 relative to both its initial checkpoint and random control on all six training patients.

However, TIR improved relative to initialisation on only two of six training patients.

The persistent failure on adult#007 remained substantial.

On adult#007:

- Initial PPO TBR70: 71.6875%.
- Random controller TBR70: 70.2917%.
- Trained PPO TBR70: 53.5833%.
- Reference TBR70: 0%.
- Trained PPO mean applied action: 0.0420 U/min.
- Reference mean applied action: 0.0297 U/min.

The trained PPO demonstrated a beneficial reduction in hypoglycaemia exposure but remained substantially inferior to the privileged reference controller.

The comparatively narrow range of patient-level mean applied actions suggests limited adaptation to heterogeneous patient dynamics. This observation does not establish that the observation representation is responsible.

#### Planned final representation comparison

A bounded observation-representation comparison is proposed using the corrected-reward Run A configuration.

Observation v1:

- History length: 20 decisions.
- Temporal context: 60 minutes.
- Insulin transformation: log(1 + u/1.0).
- Clock features: absent.
- Observation dimensions: 61.

Observation v2:

- History length: 40 decisions.
- Temporal context: 120 minutes.
- Insulin transformation: log(1 + u/0.05).
- Clock features: cyclic sine and cosine of observable simulated time of day.
- Observation dimensions: 123.

The insulin scaling constant is a fixed numerical feature transformation and does not represent a treatment recommendation.

The representation changes are bundled. The experiment cannot isolate the individual effects of history length, numerical scaling and clock features.

Both representations will use corrected-reward PPO, standard actor initialisation, identical patient and scenario training banks, and a requested budget of 250000 transitions per model.

Development seeds: 101 and 201.

The existing corrected-reward Run A checkpoint provides observation-v1 seed 101, subject to verification of configuration compatibility.

Three additional training runs are planned.

#### Representation selection rule

Observation-v2 will be adopted only if:

- Mean patient-equal validation TBR70 across the two development seeds decreases.
- TBR70 decreases on both matched seeds.
- Mean validation TIR decreases by no more than 5 percentage points.
- Mean validation TBR54 does not increase.
- No physiological validation terminations are observed.

TAR250 will additionally be reported and examined.

The TIR tolerance is a proposed engineering trade-off, not a clinical non-inferiority margin.

If these conditions are not met, the original observation representation will be retained.

Original absolute competence targets remain unchanged and their failure will be documented.

This is the final planned baseline-development experiment. No further open-ended representation or algorithm search is planned.

Observation-v2 implementation and regression verification: [PENDING]

Observation comparison results: [PENDING RUN: EXP-0-OBS]

Final baseline selection: [PENDING]

No held-out evaluation performed.

### EXP-0-OBS — Matched-seed observation representation comparison (12 December 2026)

#### Objective

Evaluate whether a longer observation history, revised applied-action scaling and cyclic clock features improve PPO glucose-control performance under the corrected negative-risk reward.

This experiment constitutes the final planned baseline-development round.

Observation v1 retains 20 history decisions, the original action-history transformation and no clock features.

Observation v2 uses 40 history decisions, an action-history scaling constant of 0.05 U/min and two cyclic clock features.

Both representations use the corrected-reward Run A configuration with standard actor initialisation and a requested training budget of 250000 transitions per model.

The representation modifications are bundled and do not permit attribution of effects to individual observation features.

#### Training provenance

| Representation | Seed | Training run |
|---|---:|---|
| v1 | 101 | 20261211T194825882625Z |
| v1 | 201 | 20261212T132900174889Z |
| v2 | 101 | 20261212T132928503506Z |
| v2 | 201 | 20261212T132940673232Z |

The existing corrected-reward Run A checkpoint was reused for observation-v1 seed 101.

Three additional training runs completed successfully.

| Representation | Seed | Requested transitions | Actual transitions | Training runtime (s) | Total runtime (s) | Throughput (transitions/s) |
|---|---:|---:|---:|---:|---:|---:|
| v1 | 201 | 250000 | 251904 | 3119.6741938999985 | 3121.826933300006 | 80.74689353540705 |
| v2 | 101 | 250000 | 251904 | 3143.9485491000014 | 3148.2097641999935 | 80.12344860799678 |
| v2 | 201 | 250000 | 251904 | 3100.3689473999984 | 3105.086187700006 | 81.24968488387465 |

All three additional runs produced `final_model.zip`.

Combined additional training transitions: 755712.

Exact saved environment and learning-configuration compatibility audit: [VERIFY].

Observation-v2 targeted test and complete regression-suite execution records: [VERIFY from terminal outputs].

#### Evaluation provenance

| Representation | Seed | Evaluation ID |
|---|---:|---|
| v1 | 101 | 20261211T204857687731Z |
| v1 | 201 | 20261212T170618540043Z |
| v2 | 101 | 20261212T170618607734Z |
| v2 | 201 | 20261212T170619213197Z |

Evaluations used the existing adult validation population comprising adult#004 and adult#005, with scenario master seeds 200000–200009.

Five controller conditions were evaluated per checkpoint.

The analysis script verified completed evaluation status, expected episode counts, controller coverage, patient/scenario pairing and absence of duplicate episode combinations.

Total evaluation episodes: 400.

Total trained PPO evaluation episodes: 80.

Trained PPO episodes per representation: 40.

Trained PPO episodes per training seed and representation: 20.

Evaluation runtime and total simulator decision counts: [PENDING].

#### Patient-level trained PPO outcomes

| Representation | Seed | Patient | TIR (%) | TBR70 (%) | TBR54 (%) | TAR180 (%) | TAR250 (%) |
|---|---:|---|---:|---:|---:|---:|---:|
| v1 | 101 | adult#004 | 41.8333 | 57.9375 | 40.5000 | 0.2292 | 0.0000 |
| v1 | 101 | adult#005 | 85.0833 | 0.0000 | 0.0000 | 14.9167 | 0.0000 |
| v1 | 201 | adult#004 | 28.9583 | 71.0417 | 57.6667 | 0.0000 | 0.0000 |
| v1 | 201 | adult#005 | 79.1875 | 0.0000 | 0.0000 | 20.8125 | 0.1250 |
| v2 | 101 | adult#004 | 39.0417 | 60.7917 | 47.2083 | 0.1667 | 0.0000 |
| v2 | 101 | adult#005 | 94.5000 | 0.8958 | 0.0000 | 4.6042 | 0.1667 |
| v2 | 201 | adult#004 | 55.0165 | 39.8513 | 33.6238 | 5.1322 | 0.0000 |
| v2 | 201 | adult#005 | 71.5208 | 0.0000 | 0.0000 | 28.4792 | 0.8542 |

Additional patient-level outcomes:

| Representation | Seed | Patient | Mean applied action (U/min) | Mean cumulative reward | Completion (%) | Termination fraction |
|---|---:|---|---:|---:|---:|---:|
| v1 | 101 | adult#004 | 0.0421 | -75.8653 | 100.0000 | 0.0 |
| v1 | 101 | adult#005 | 0.0456 | -17.9607 | 100.0000 | 0.0 |
| v1 | 201 | adult#004 | 0.0533 | -100.5505 | 100.0000 | 0.0 |
| v1 | 201 | adult#005 | 0.0437 | -20.3961 | 100.0000 | 0.0 |
| v2 | 101 | adult#004 | 0.0526 | -83.7145 | 100.0000 | 0.0 |
| v2 | 101 | adult#005 | 0.0530 | -11.2766 | 100.0000 | 0.0 |
| v2 | 201 | adult#004 | 0.0517 | -76.8907 | 97.3125 | 0.4 |
| v2 | 201 | adult#005 | 0.0346 | -29.7223 | 100.0000 | 0.0 |

#### Training-seed aggregates

| Representation | Seed | TIR (%) | TBR70 (%) | TBR54 (%) | TAR180 (%) | TAR250 (%) | Completion (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1 | 101 | 63.4583 | 28.9688 | 20.2500 | 7.5729 | 0.0000 | 100.0000 |
| v1 | 201 | 54.0729 | 35.5208 | 28.8333 | 10.4062 | 0.0625 | 100.0000 |
| v2 | 101 | 66.7708 | 30.8438 | 23.6042 | 2.3854 | 0.0833 | 100.0000 |
| v2 | 201 | 63.2686 | 19.9257 | 16.8119 | 16.8057 | 0.4271 | 98.6562 |

#### Representation-level comparison

Patient-level means were first calculated across evaluation scenarios, followed by equal weighting of patients within training seeds and equal weighting of training seeds within representations.

| Metric | Observation v1 | Observation v2 | V2 minus V1 |
|---|---:|---:|---:|
| TIR (%) | 58.7656 | 65.0197 | +6.2541 pp |
| TBR70 (%) | 32.2448 | 25.3847 | -6.8601 pp |
| TBR54 (%) | 24.5417 | 20.2080 | -4.3336 pp |
| TAR180 (%) | 8.9896 | 9.5956 | +0.6060 pp |
| TAR250 (%) | 0.0312 | 0.2552 | +0.2240 pp |
| Mean applied action (U/min) | 0.0462 | 0.0480 | +0.0018 |
| Mean cumulative reward | -53.6931 | -50.4010 | +3.2921 |
| Completion (%) | 100.0000 | 99.3281 | -0.6719 pp |
| Termination fraction | 0.0000 | 0.1000 | +0.1000 |

The representation-level means indicate improved observed TIR, TBR70 and TBR54 under observation-v2.

However, these improvements were not consistent across training seeds.

#### Matched-seed differences: v2 minus v1

| Metric | Seed 101 | Seed 201 |
|---|---:|---:|
| TIR (pp) | +3.3125 | +9.1957 |
| TBR70 (pp) | +1.8750 | -15.5952 |
| TBR54 (pp) | +3.3542 | -12.0214 |
| TAR180 (pp) | -5.1875 | +6.3994 |
| TAR250 (pp) | +0.0833 | +0.3646 |
| Mean cumulative reward | -0.5826 | +7.1668 |
| Completion (pp) | 0.0000 | -1.3438 |
| Termination fraction | 0.0000 | +0.2000 |

Observation-v2 increased TBR70 and TBR54 under seed 101 while reducing both under seed 201.

This demonstrates substantial seed-dependent variability in the observed representation comparison.

Four physiological validation terminations occurred under observation-v2 seed 201, all associated with adult#004.

No physiological validation terminations occurred under observation-v1.

Specific termination causes and missing-horizon sensitivity analysis: [PENDING].

#### Predeclared selection rule

| Criterion | Outcome |
|---|---|
| Lower mean TBR70 | Pass |
| Lower TBR70 on both matched seeds | Fail |
| TIR loss no greater than 5 pp | Pass |
| No increase in mean TBR54 | Pass |
| No v2 physiological validation terminations | Fail |

The automated selection script returned:

`rule_based_selection: v1`

The reported TAR250 difference was 0.22395833333333331 percentage points.

Observation-v2 satisfied three of the five required adoption conditions.

Observation-v1 is retained in accordance with the predeclared selection rule.

No selection criteria were retrospectively adjusted.

This decision does not establish that observation-v1 is intrinsically superior. Observation-v2 demonstrated promising average improvements but failed the required consistency and episode-completion criteria.

#### Analysis outputs

Analysis script:

`scripts/summarise_obs_exp.py`

Processed results:

- `results/processed/EXP-0-OBS/combined_episodes.csv`
- `results/processed/EXP-0-OBS/patient_means.csv`
- `results/processed/EXP-0-OBS/seed_means.csv`
- `results/processed/EXP-0-OBS/representation_means.csv`
- `results/processed/EXP-0-OBS/paired_seed_differences.csv`
- `results/processed/EXP-0-OBS/selection.json`

#### Baseline development conclusion

The completed development programme investigated training duration, reward formulation, physiological termination correction, actor initialisation and observation representation.

The original baseline competence targets remain unmet.

The retained observation-v1 configuration demonstrates beneficial learning on several development metrics but exhibits substantial residual hypoglycaemic exposure and heterogeneous performance across virtual patients.

Proceeding with this weaker learned baseline requires an explicitly documented deviation from the original competence gate.

The rationale for proceeding is that the primary research question concerns allocation of reference-controller interventions using ensemble disagreement, rather than development of an optimal glucose controller.

The same frozen learned ensemble will be used across all relevant deferral comparison conditions.

Observation-v1 with corrected negative-risk termination-aware reward and standard actor initialisation is selected for the main study, subject to the final configuration and protocol audit.

No further baseline hyperparameter or observation-representation search is planned.

The development seeds 101 and 201 will not be reused as independent main-study training replicates.

All results remain simulation-only development evidence.

No held-out patients or test scenarios have been evaluated.

### EXP-0-OBS — Final termination and missing-horizon sensitivity audit

Completed the investigation of physiological validation terminations associated with observation-v2.

Four physiological terminations occurred under observation-v2, training seed 201. All four occurred on validation patient adult#004.

| Episode seed | Completed decisions | Completion (%) | Final simulated BG (mg/dL) |
|---|---:|---:|---:|
| 200000 | 471 | 98.125000 | 9.970062 |
| 200002 | 379 | 78.958333 | 9.977436 |
| 200004 | 468 | 97.500000 | 9.828140 |
| 200006 | 473 | 98.541667 | 9.886125 |

All four episodes terminated with simulated BG below 10 mg/dL, consistent with low-glucose physiological termination.

#### Missing-horizon sensitivity analysis

| Representation | Seed | Observed TBR70 (%) | Lower bound (%) | Upper bound (%) | Observed TIR (%) | TIR lower bound (%) | TIR upper bound (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1 | 101 | 28.9688 | 28.9688 | 28.9688 | 63.4583 | 63.4583 | 63.4583 |
| v1 | 201 | 35.5208 | 35.5208 | 35.5208 | 54.0729 | 54.0729 | 54.0729 |
| v2 | 101 | 30.8438 | 30.8438 | 30.8438 | 66.7708 | 66.7708 | 66.7708 |
| v2 | 201 | 19.9257 | 19.4688 | 20.8125 | 63.2686 | 62.5208 | 63.8646 |

The missing-horizon sensitivity analysis accounts for uncertainty introduced by incomplete physiological episodes.

Even under the pessimistic TBR70 upper bound, observation-v2 seed 201 achieved approximately 14.71 percentage points less TBR70 than its matched observation-v1 checkpoint.

Therefore, premature termination alone does not explain the observed reduction in hypoglycaemic exposure.

Nevertheless, observation-v2 failed two of the five predeclared representation-selection criteria:

- Consistent TBR70 improvement across both matched training seeds.
- Absence of physiological validation terminations.

Observation-v1 remains selected according to the predeclared decision rule.

No retrospective adjustment of the selection criteria has been made.

#### Repository provenance

The matched-seed observation comparison and associated research log were committed and pushed successfully under commit:

`3ecef25` — Complete matched-seed observation comparison and retain v1 baseline.

A subsequent evaluator modification was committed and pushed under:

`aee3b98` — Minor Change in script.

A trailing-whitespace warning was identified in `scripts/evaluate_glucose.py`. This is a formatting issue and has not been identified as a functional defect.

#### Baseline development conclusion

The baseline development programme has investigated:

- Extended PPO training duration.
- Alternative negative-risk reward formulation.
- Reward scaling and physiological termination correction.
- Training-informed actor initialisation.
- Within-training-population performance.
- Cross-patient generalisation.
- Observation history length and feature representation.
- Matched-seed variability.

The original baseline competence criteria remain unmet.

However, the retained PPO configuration demonstrates beneficial learning relative to initial and random policies on several development metrics, particularly within the training population.

The primary research contribution remains uncertainty-guided intervention allocation, rather than development of an optimal glucose controller.

Observation-v1, corrected negative-risk reward and standard actor initialisation remain selected for the main study.

The baseline-development phase is closed. No further open-ended observation, reward or algorithm tuning is planned.

Formal main-study protocol and training configuration freeze remain pending.

---

### EXP-1-DEV — Ensemble prediction implementation and verification (13 December 2026)

#### Objective

Implement and verify the common ensemble prediction mechanism required for the uncertainty-guided policy deferral study.

The ensemble implementation must provide:

- Deterministic predictions from independently trained PPO members.
- An ensemble mean action.
- A reproducible policy disagreement statistic.
- Compatibility with the existing normalised simulator action interface.
- Step-level prediction diagnostics for subsequent gating and uncertainty analysis.
- Separation between learned-policy prediction and reference-controller intervention decisions.

This development milestone implements the shared learned-policy component that will subsequently be reused across ungated, disagreement-guided, random-deferral and observable-risk-guided conditions.

#### Implementation

Created:

- `src/agents/ensemble.py`
- `tests/test_ensemble.py`
- `scripts/smoke_test_ensemble.py`

The ensemble module contains three components.

`EnsemblePrediction`

An immutable prediction record containing:

- `member_actions`
- `mean_action`
- `disagreement`
- `saturated_members`

The record also provides `as_action()` to convert the ensemble mean into the float32 scalar-action array required by the existing action mapping.

`PolicyEnsemble`

Accepts a collection of PPO-compatible models and evaluates their deterministic predictions on a common observation.

The implementation verifies:

- At least two ensemble members are supplied.
- Duplicate model object instances are rejected.
- Member observation spaces are identical.
- Member action spaces are identical.
- The action space is scalar and normalised to [-1, 1].
- Input observations belong to the expected observation space.
- Individual member predictions have the expected shape.
- Individual predictions are finite and within the normalised action bounds.

The implementation rejects invalid outputs rather than silently modifying unexpected member predictions.

`EnsembleController`

Connects `PolicyEnsemble` to the existing controller interface:

- `reset()`
- `predict(observation, env)`

The mean normalised action is converted to the existing native simulator action format using `env.action_mapping.to_native()`.

The most recent ensemble prediction is retained in `last_prediction` for subsequent diagnostic logging.

The existing rollout interface is unchanged at this implementation stage.

Inherited Stable-Baselines3 PPO and SimGlucose source code remain unchanged.

#### Mathematical formulation

For an ensemble of K independently trained PPO policies receiving common observation o, each member produces a deterministic bounded normalised action:

a_k = π_k(o)

The ensemble action is the arithmetic mean:

μ = (1/K) Σ a_k

The disagreement statistic is the sample standard deviation:

s = sqrt[(1/(K−1)) Σ (a_k−μ)²]

The implementation uses NumPy standard deviation with `ddof=1`.

Disagreement is measured in the normalised action space before conversion to the native simulator action interface.

Member saturation is recorded as the number of predictions equal to either normalised action boundary.

The disagreement statistic represents variation between deterministic policy action predictions. It is not a calibrated epistemic uncertainty estimate, a physiological risk probability or a safety guarantee.

Identical member predictions produce zero disagreement irrespective of the quality of the shared proposed action. Systematic errors shared across ensemble members may therefore remain undetected.

#### Unit and regression testing

The ensemble test suite covers:

- Arithmetic mean calculation.
- Sample standard deviation calculation.
- Identical-member disagreement.
- Preservation of member prediction ordering.
- Action saturation accounting.
- Mean action bounds.
- Identical observations supplied to all members.
- Deterministic prediction mode.
- Repeated prediction consistency.
- Action-array shape and dtype.
- Insufficient ensemble membership.
- Duplicate model object rejection.
- Observation-space compatibility.
- Action-space compatibility.
- Rejection of non-finite and out-of-bounds actions.
- Rejection of invalid action shapes.
- Rejection of invalid observations.
- Native simulator action conversion.
- Prediction-record retention and reset behaviour.
- Environment compatibility checks.

The targeted ensemble tests and complete regression suite were reported as passing successfully.

The ensemble test file contains 20 test methods.

Exact executed test counts and runtime values from the local unittest output remain [VERIFY].

No test failures were reported.

#### Real-checkpoint ensemble smoke test

Executed:

`python -m scripts.smoke_test_ensemble`

Two existing observation-v1 development PPO checkpoints were loaded:

Member 1:

- Training seed: 101
- Training run: `20261211T194825882625Z`
- Directory: `results/raw/EXP-0/reward_terminal_A/20261211T194825882625Z`

Member 2:

- Training seed: 201
- Training run: `20261212T132900174889Z`
- Directory: `results/raw/EXP-0/observation_v1_seed_201/20261212T132900174889Z`

The smoke-test script checks saved environment configuration compatibility after resolving backward-compatible observation defaults.

Successful execution confirms that the two saved environment configurations passed this compatibility check.

Both models use the retained 61-dimensional observation representation.

These are previously trained development checkpoints. They do not constitute an independent main-study ensemble replicate and will not be counted towards the main experimental training budget.

#### Initial ensemble prediction

| Parameter | Observed value |
|---|---:|
| Ensemble members | 2 |
| Observation shape | (61,) |
| Member 1 normalised action | -0.07109420001506805 |
| Member 2 normalised action | -0.100673608481884 |
| Ensemble mean action | -0.08588390424847603 |
| Sample disagreement | 0.020915800310372337 |
| Saturated members | 0 |

The smoke-test script independently recalculates the arithmetic mean and sample standard deviation from the member predictions.

Both numerical consistency assertions passed.

#### Simulator integration

A shortened 30-minute simulator episode was conducted to verify compatibility between the ensemble controller and the existing rollout infrastructure.

Smoke-test configuration:

- Patient: adult#001
- Scenario master seed: 100000
- Gymnasium seed: 42
- Observation dimensions: 61
- Ensemble members: 2
- Horizon: 30 minutes
- Sampling interval: 3 minutes
- Expected decisions: 10

Recorded component seeds:

| Component | Seed |
|---|---:|
| Patient | 1159519605 |
| Sensor | 3716448092 |
| Scenario | 468854713 |

#### Rollout completion

| Metric | Observed value |
|---|---:|
| Completed decisions | 10 |
| Expected decisions | 10 |
| Elapsed simulated minutes | 30.0 |
| Missing simulated minutes | 0.0 |
| Completion (%) | 100.0 |
| Horizon reached | True |
| Physiological termination | False |
| Horizon truncation | True |

The ensemble controller successfully completed the configured simulation horizon.

Termination and truncation were reported correctly.

#### Simulated glucose outcomes

| Metric | Observed value |
|---|---:|
| Initial BG (mg/dL) | 137.50751912025453 |
| Mean BG (mg/dL) | 138.91470242354686 |
| BG standard deviation (mg/dL) | 0.4793861409222752 |
| BG coefficient of variation (%) | 0.34509388319505657 |
| Minimum BG (mg/dL) | 137.8754765560138 |
| Maximum BG (mg/dL) | 139.391406732252 |
| Final BG (mg/dL) | 139.391406732252 |
| TIR (%) | 100.0 |
| TBR70 (%) | 0.0 |
| TBR54 (%) | 0.0 |
| TAR180 (%) | 0.0 |
| TAR250 (%) | 0.0 |

All ten recorded glucose intervals fell within the defined target range.

Because the smoke-test episode completed the entire shortened horizon, all missing-horizon sensitivity bounds were identical to their corresponding observed range percentages.

These glucose outcomes are software-verification observations only. A single 30-minute episode on a training patient cannot establish controller competence, generalisation or ensemble superiority.

#### Reward and simulated insulin metrics

| Metric | Observed value |
|---|---:|
| Cumulative reward | -0.3221024771247663 |
| Mean step reward | -0.03221024771247663 |
| Total applied simulated insulin (U) | 1.3625499999999997 |
| Mean applied simulator action (U/min) | 0.045418333333333324 |
| Maximum applied simulator action (U/min) | 0.045725 |

The shortened horizon was used exclusively for software verification.

Reward values from this episode are not directly comparable with the previous full-day development evaluations.

#### Final recorded ensemble prediction

| Parameter | Observed value |
|---|---:|
| Member 1 normalised action | -0.050681307911872864 |
| Member 2 normalised action | -0.14569500088691711 |
| Ensemble mean action | -0.09818815439939499 |
| Sample disagreement | 0.06718482660823043 |
| Saturated members | 0 |

The ensemble produced different disagreement values at different observations during the short rollout.

This establishes that the two loaded development policies do not produce identical predictions throughout the tested episode.

It does not establish that disagreement predicts subsequent adverse glucose outcomes or detects virtual-population shift.

Those questions remain the subject of the main experimental study.

#### Deferral accounting

The smoke test used the ungated `EnsembleController`.

The following metrics were therefore returned as null:

- `deferral_count`
- `deferral_rate_pct`
- `deferral_minutes`
- `action_changed_count`
- `action_changed_rate_pct`
- `changed_given_deferral_pct`

These values are expected because the existing rollout has not yet been extended to record intervention decisions.

Null values represent metrics that are not currently applicable, rather than measured zero deferral rates.

#### Verification outcome

The real-checkpoint smoke test completed successfully and reported:

`Ensemble smoke test passed`

The following implementation properties have now been demonstrated:

- Existing trained PPO checkpoints can be loaded together.
- The retained observation representation is compatible across both members.
- Deterministic member predictions can be aggregated correctly.
- Sample disagreement can be calculated reproducibly.
- Ensemble predictions can be converted through the existing action mapper.
- The resulting controller is compatible with the existing simulator rollout.
- The shortened simulator episode completes with correct termination and truncation accounting.
- The most recent ensemble prediction remains accessible after rollout completion.

The ensemble prediction implementation is considered operational for subsequent gating development.

#### Limitations and outstanding verification

- The smoke test uses only two development members.
- Duplicate Python model object detection does not establish independent training provenance.
- Future checkpoint-loading infrastructure must verify training seeds, configuration compatibility and checkpoint hashes.
- Exact executed unit-test counts and runtimes require confirmation from saved terminal output.
- Full-day ensemble performance has not yet been evaluated.
- State-dependent disagreement has not yet been associated with subsequent glucose outcomes.
- No uncertainty calibration has been performed.
- No intervention threshold has been selected.
- No deferral decisions have been implemented or evaluated.
- No matched-rate comparator has been evaluated.
- The final number of members and independent ensemble replicates remains to be formally frozen.
- The original baseline competence failure must remain documented as a protocol deviation.
- The smoke-test results provide software-verification evidence only and do not constitute clinical evidence.

#### Next implementation milestone

Implement the common policy deferral interface.

Planned files:

- `src/gating/gates.py`
- `src/agents/gated_controller.py`
- `tests/test_gates.py`
- `tests/test_gating_integration.py`

Planned gating conditions:

- Never defer.
- Always defer.
- Ensemble disagreement threshold.
- Independent random deferral.
- Observable-risk comparator.

Extend the shared rollout infrastructure to record:

- Individual member predictions.
- Ensemble mean action.
- Disagreement score.
- Saturated member count.
- Reference-selection decision.
- Proposed learned action.
- Selected simulator action.
- Whether the selected intervention changed the effective applied simulator action.

The required controller-equivalence tests are:

- Ungated ensemble equals gated ensemble when the gate never selects the reference.
- Always-deferring ensemble equals the standalone reference controller under matched simulation conditions.

The primary controlled comparison will reuse the same frozen ensemble and reference controller across disagreement-guided, random-deferral and observable-risk-guided conditions.

Main independent ensemble training: [PENDING]

Validation-only gate calibration: [PENDING]

Held-out population-shift evaluation: [PENDING]

No held-out patient or test scenario evaluation has been performed.

### EXP-1-DEV — Ensemble verification and policy deferral implementation (13 December 2026)

#### Additional ensemble verification

The previously implemented ensemble prediction module was verified using targeted unit tests and the complete regression suite.

| Test suite | Tests executed | Runtime (s) | Outcome |
|---|---:|---:|---|
| Ensemble unit tests | 20 | 0.027 | Pass |
| Complete pre-gating regression suite | 143 | 21.541 | Pass |

These results resolve the outstanding test-count and runtime verification from the preceding ensemble implementation entry.

The real-checkpoint ensemble smoke test also completed successfully, as previously documented.

The ensemble implementation, tests, smoke-test script and associated research log were committed and pushed successfully under:

`7ee70ab` — Implement and verify deterministic PPO ensemble prediction and disagreement.

#### Objective

Implement the shared policy deferral mechanism required for the controlled comparison between disagreement-guided, random and observable-risk-guided intervention allocation.

The implementation must preserve the same underlying learned PPO ensemble across the relevant experimental conditions and modify only the intervention-selection rule.

The required software-equivalence properties are:

- The gated ensemble must reproduce the ungated ensemble when deferral is disabled.
- The gated ensemble must reproduce the standalone reference controller when deferral is always enabled.

#### Implementation files

Created:

- `src/gating/gates.py`
- `src/agents/gated_controller.py`
- `tests/test_gates.py`
- `tests/test_gating_integration.py`
- `scripts/smoke_test_gating.py`

Modified:

- `src/eval/rollout.py`

No modifications were made to the inherited PPO algorithm or upstream SimGlucose implementation.

#### Gate decision interface

Implemented an immutable `GateDecision` record containing:

- `deferred`: binary reference-selection decision.
- `score`: numerical score associated with the decision, or null when not applicable.

All gate implementations expose a common `reset()` and `decide(observation, prediction)` interface.

Implemented the following decision mechanisms:

**ConstantGate**

Produces a fixed binary decision.

Used to establish never-defer and always-defer controller-equivalence properties.

**DisagreementGate**

Selects the reference when the sample standard deviation of deterministic ensemble-member predictions exceeds a configured threshold.

Decision rule:

d_t = 1[s_t > τ_s]

where s_t is the sample standard deviation of member predictions in the normalised action space.

A strict greater-than comparison is used. Scores equal to the threshold do not trigger deferral.

**RandomGate**

Selects the reference according to a configured Bernoulli probability.

Decision rule:

d_t = 1[U_t < p]

where U_t is sampled uniformly from [0,1).

The random gate uses a dedicated NumPy random-number generator, initialised independently of the simulator random-number generators.

The generator is reset at the beginning of each episode using its configured seed.

The specified probability represents an intervention probability, not a guaranteed realised intervention fraction.

**ObservableRiskGate**

Uses current observable CGM as a simple hypoglycaemia-oriented ranking score.

The score is:

r_t = -100 × o_t[0]

where o_t[0] contains the current CGM divided by 100.

Lower observable CGM corresponds to a higher ranking score.

The gate selects the reference when the score exceeds a configured threshold.

The gate does not receive privileged physiological variables, patient identity, future disturbance information or the environment object.

This score is a simple experimental comparator, not a calibrated physiological risk estimate or clinical intervention rule.

#### Common gated controller

Implemented `GatedController` as an extension of the verified `EnsembleController`.

At each simulator decision:

1. Evaluate deterministic predictions from the shared learned ensemble.
2. Calculate the ensemble mean action and disagreement.
3. Convert the learned proposal into the native simulator action representation.
4. Evaluate the configured gate.
5. Calculate the reference-controller proposal.
6. Execute either the learned or reference native action according to the gate decision.

Only one simulator transition is executed per decision.

The complete native reference action is retained, including its basal and bolus components. The reference is not restricted to the narrower learned-policy action bounds.

The reference controller is evaluated at every decision, including decisions where its proposal is not selected. This provides a consistent reference-update convention and makes both candidate action proposals available for diagnostic logging.

The reference controller remains a privileged simulator comparator. All gated experimental conditions will have access to the same reference implementation.

The controller retains:

- `last_prediction`
- `last_decision`
- `last_learned_action`
- `last_reference_action`

These records support step-level intervention accounting.

#### Rollout and deferral accounting

Extended the common rollout pipeline to record ensemble predictions and intervention decisions.

New trajectory diagnostics include:

- Individual member predictions.
- Ensemble mean normalised action.
- Ensemble disagreement.
- Number of saturated members.
- Gate type.
- Gate score.
- Binary deferral decision.
- Binary effective action-change indicator.
- Requested learned basal and bolus components.
- Pump-processed learned action rate.
- Requested reference basal and bolus components.

The same diagnostic column structure is retained across all controller types.

For controllers without applicable ensemble diagnostics, the corresponding fields are recorded as null.

For the ungated ensemble, deferral and effective action-change indicators are explicitly recorded as false.

This distinguishes measured zero deferrals from non-applicable deferral metrics.

Deferral rate is defined as:

100 × (number of reference selections / completed simulator decisions).

Effective action change is defined by comparing the applied simulator action rate against the pump-processed learned proposal at the same decision.

The comparison accounts for simulator pump quantisation and clipping.

An absolute floating-point tolerance of 1e-12 is used, with zero relative tolerance.

An effective action change is counted only when a deferral occurs and the resulting applied action rate differs from the learned proposal.

The implementation also checks that an undeferred ensemble action agrees with the pump-processed learned proposal.

Existing episode metric functionality is reused to calculate:

- Deferral count.
- Deferral rate.
- Deferral duration.
- Effective action-change count.
- Effective action-change rate.
- Percentage of deferrals that changed the effective action.

The recorded alternative action proposal does not establish the counterfactual glucose trajectory that would have occurred if that alternative had been executed.

#### Gate unit testing

Executed:

`python -m unittest discover -s tests -p "test_gates.py" -v`

Result:

13 tests passed in 0.085 seconds.

Verified:

- Constant gate decisions.
- Disagreement threshold triggering.
- Disagreement below-threshold behaviour.
- Deterministic threshold-tie handling.
- Observable-risk score ranking.
- Observable-risk threshold decisions.
- Rejection of invalid observable CGM.
- Rejection of invalid gate parameters.
- Random gate probability extremes.
- Random gate decision-rule correctness.
- Random gate reproducibility.
- Independence from the global NumPy random state.
- Required random generator reset behaviour.

#### Gating integration testing

Executed:

`python -m unittest discover -s tests -p "test_gating_integration.py" -v`

Result:

5 tests passed in 0.816 seconds.

Verified:

- Never-defer gated controller matches the ungated ensemble.
- Always-defer gated controller matches the standalone reference.
- Correct random deferral accounting.
- Correct accounting when a deferral does not change the effective action.
- Deterministic random-gate replay following episode reset.

The equivalence tests compare simulator trajectories and physical outcomes while excluding controller-specific intervention metadata.

These tests establish the required extreme-condition equivalence properties within the tested simulator configurations.

#### Complete regression suite

Executed Python syntax compilation for all five newly implemented or modified gate and test modules.

No compilation errors were reported.

Executed:

`python -m unittest discover -s tests -v`

Result:

161 tests passed in 19.345 seconds.

All existing simulator, observation, action-mapping, reward, patient-partition, scenario-partition, ensemble, reference-controller, episode-metric and rollout regression tests continued to pass.

The full-day paired-disturbance regression test also reported:

- Paired decisions: 480.
- Nonzero meal intervals: 2.
- Matched simulated minutes: 1440.0.

This verifies paired meal disturbances for the specific tested full-day configuration.

It does not independently establish disturbance equivalence for every future patient, scenario or controller trajectory.

#### Real-checkpoint gating smoke test

Executed:

`python -m scripts.smoke_test_gating`

The smoke test reused the two existing observation-v1 development PPO checkpoints:

- Corrected-reward Run A, training seed 101.
- Observation-v1 development model, training seed 201.

The saved environment configurations passed the compatibility check.

The smoke test used:

- Patient: adult#001.
- Scenario master seed: 100000.
- Gymnasium seed: 42.
- Simulation horizon: 30 minutes.
- Decision interval: 3 minutes.
- Expected decisions per episode: 10.
- Ensemble members: 2.

Seven controller conditions were evaluated.

Illustrative software-testing gate parameters:

- Disagreement threshold: 0.05.
- Random deferral probability: 0.4.
- Random gate seed: 9101.
- Observable-risk threshold: -100.0.

These parameters are software-verification settings only. They have not been calibrated for the main experimental study.

#### Smoke-test intervention results

| Controller | Completed decisions | Completion (%) | Terminated | Deferral count | Deferral rate (%) | Effective action changes |
|---|---:|---:|---|---:|---:|---:|
| B_ungated | 10 | 100.0 | False | 0 | 0.0 | 0 |
| C_never | 10 | 100.0 | False | 0 | 0.0 | 0 |
| C_always | 10 | 100.0 | False | 10 | 100.0 | 10 |
| C_disagreement | 10 | 100.0 | False | 6 | 60.0 | 6 |
| D_reference | 10 | 100.0 | False | N/A | N/A | N/A |
| F_random | 10 | 100.0 | False | 3 | 30.0 | 3 |
| G_observable_risk | 10 | 100.0 | False | 0 | 0.0 | 0 |

All seven episodes completed successfully without physiological termination.

Combined simulator decisions: 70.

All selected reference interventions changed the effective applied simulator action in this particular smoke test.

The percentage of deferrals resulting in effective action change was 100% for the always-defer, disagreement and random-deferral conditions.

For conditions without deferrals, the corresponding conditional percentage was undefined and recorded as null.

#### Smoke-test glucose and simulated insulin outcomes

| Controller | Total applied simulated insulin (U) | Mean simulated BG (mg/dL) |
|---|---:|---:|
| B_ungated | 1.3625499999999997 | 138.91470242354686 |
| C_never | 1.3625499999999997 | 138.91470242354686 |
| C_always | 0.63375 | 138.91693058486823 |
| C_disagreement | 0.9285 | 138.9148111713095 |
| D_reference | 0.63375 | 138.91693058486823 |
| F_random | 1.14205 | 138.91633096269584 |
| G_observable_risk | 1.3625499999999997 | 138.91470242354686 |

The smoke test reported:

`B = C_never: PASSED`

`D = C_always: PASSED`

`Gating smoke test passed`

The physical trajectory equivalence assertions therefore passed using both mock-policy integration tests and actual trained PPO development checkpoints.

#### Interpretation

The implementation successfully separates learned-policy prediction from reference-intervention allocation.

The never-defer and always-defer conditions reproduce their corresponding standalone controllers under the tested matched simulation conditions.

The random-deferral gate produced three interventions across ten decisions despite its configured probability of 0.4. This is consistent with finite-sample stochastic variation.

The disagreement gate produced six interventions, whereas the random gate produced three.

The observed intervention-rate difference illustrates the importance of subsequent rate calibration and matched-rate analysis.

The smoke test does not support a conclusion about the relative performance of disagreement, random or observable-risk-guided deferral.

The episodes are shortened software-verification runs, use development checkpoints and a training patient, and employ uncalibrated thresholds.

The glucose outcomes and applied simulator actions are reported solely as implementation-verification evidence.

No clinical efficacy or safety conclusion is supported.

#### Repository status

The new gating implementation files were staged for commit.

The staged diff contained six affected implementation and verification files, with 1153 insertions and 15 deletions before the research-log addition.

Trailing-whitespace warnings were reported at lines 181 and 191 of `src/eval/rollout.py`.

These are formatting issues and do not invalidate the successful functional test results.

Whitespace correction and gating implementation commit: [PENDING].

#### Outstanding main-study requirements

The shared ensemble and gating implementation is operational.

The following requirements remain outstanding:

- Formal main-study training configuration freeze.
- Final independent ensemble size and replicate count.
- Main-study seed manifest.
- Independent checkpoint training and provenance verification.
- Full-day gated-controller verification with realised intervention accounting.
- Validation-only disagreement and observable-risk threshold calibration.
- Fixed random-deferral probability selection.
- Prespecified realised-rate comparison methodology.
- Held-out patient evaluation enablement.
- Patient- and ensemble-aware statistical aggregation.
- Final research paper and reproducibility audit.

The original baseline competence targets remain unmet. This must be explicitly recorded as a protocol deviation before commencing the formal main experiments.

No additional baseline-development search is planned.

Independent ensemble training: [PENDING RUN: EXP-1].

Validation-only calibration: [PENDING RUN: EXP-2].

Held-out population-shift evaluation: [PENDING RUN: EXP-3].

No held-out patient or test scenario evaluation has been performed.

### EXP-1 — Main independent ensemble-training preparation (13 December 2026)

Reviewed the saved corrected-reward Run A training and environment configurations.

Observation-v1 remains selected following the completed development programme and predeclared matched-seed representation comparison.

The original baseline competence criteria remain unmet and this limitation is recorded explicitly in the main training protocol.

The existing PPO training script is retained without algorithmic modification.

The main-study design consists of five independent ensembles with five independently trained members per ensemble.

Proposed training seeds: 1001–1025.

Requested transitions per member: 250000.

Expected actual transitions per member: 251904.

Expected combined main-study transitions: 6297600.

The first member of every ensemble is predesignated as the single-policy comparator.

No development checkpoints will be reused as main-study members.

The increase from three to five members per ensemble is recorded as a protocol amendment.

Hardware resources reported before training preparation:

- Physical CPU cores: 14.
- Logical CPU processors: 20.
- Available RAM: 2.62 GiB.
- Available disk space: 147.24 GiB.

The initial planned execution uses two concurrent CPU training processes with one PyTorch thread per process.

Training orchestration implementation:

- `scripts/train_ensemble.py`
- `tests/test_ensemble_training.py`

The orchestration module prepares frozen member configurations, launches pending training jobs, retains incomplete attempts and audits completed checkpoint provenance.

Five orchestration unit tests passed in the code-generation environment. Local repository test results: [PENDING].

Frozen configuration generation: [PENDING confirmation of local execution].

Main training implementation commit: [PENDING].

Main independent training results: [PENDING RUN: EXP-1].

No validation or held-out performance has been used to select individual main-study checkpoints.

### EXP-1 — Independent PPO ensemble training completed (14 December 2026)

#### Execution

Main independent ensemble training was launched using:

`python -m scripts.train_ensemble run --workers 3`

The execution used three concurrent CPU training processes.

This overrides the default two-worker execution setting without changing the frozen PPO learning configuration, environment configuration, training seeds or transition budget.

Training was conducted using the frozen observation-v1 representation and corrected negative-risk termination-aware reward.

The main-study design comprised five independent ensembles, each containing five independently trained PPO members.

All policies were trained from random initialisation. Previously trained development checkpoints were not reused.

#### Ensemble membership

| Ensemble | Member 1 | Member 2 | Member 3 | Member 4 | Member 5 |
|---|---:|---:|---:|---:|---:|
| E01 | 1001 | 1002 | 1003 | 1004 | 1005 |
| E02 | 1006 | 1007 | 1008 | 1009 | 1010 |
| E03 | 1011 | 1012 | 1013 | 1014 | 1015 |
| E04 | 1016 | 1017 | 1018 | 1019 | 1020 |
| E05 | 1021 | 1022 | 1023 | 1024 | 1025 |

All 25 training jobs reported successful completion.

#### Pre-execution verification

The complete regression suite passed 166 tests in 23.381 seconds.

The frozen training configuration, seed manifest, 25 member configurations, orchestration implementation and protocol were committed and pushed successfully.

Frozen configuration commit:

`1048c789ff019f890f27c28e5fba896af1fe0677`

Training commit consistency was subsequently verified by the checkpoint audit.

Exact training commit extracted from checkpoint index: [PENDING].

#### Training budget

| Parameter | Value |
|---|---:|
| Independent ensemble replicates | 5 |
| Members per ensemble | 5 |
| Total trained policies | 25 |
| Requested transitions per policy | 250000 |
| Actual transitions per policy | 251904 |
| Combined requested transitions | 6250000 |
| Combined actual transitions | 6297600 |
| Completed policies | 25 |
| Incomplete policies | 0 |
| Recorded training attempts per member | 1 |
| Additional training attempts | 0 |

The actual combined training budget matched the predeclared budget exactly.

No unsuccessful or incomplete training attempts were reported by the verification stage.

#### Checkpoint verification

Executed:

`python -m scripts.train_ensemble verify`

The verification command accepted all 25 completed member runs.

The verification implementation checks:

- Training completion status.
- Unique completed attempt per member.
- Saved experiment configuration compatibility.
- Saved resolved environment configuration compatibility.
- Training seed agreement with the frozen manifest.
- Requested and actual transition budgets.
- Frozen configuration hashes.
- Patient and scenario manifest hashes.
- Presence of initial and final checkpoints.
- Uniqueness of initial and final checkpoint file hashes.
- Consistency of recorded training commits.
- Consistency of recorded Python, PyTorch and package versions.

The verification stage completed successfully and reported:

`Completed: 25/25`

`Total actual transitions: 6297600`

The following checkpoint index was generated:

`results/processed/EXP-1/checkpoint_index.json`

The index records ensemble membership, member identity, training seeds, exact checkpoint paths, checkpoint hashes, training commits and training summaries.

This index will be used as the authoritative model-loading manifest for subsequent validation and held-out evaluations.

Only final checkpoints are retained for main-study evaluation.

No validation or held-out outcome-based checkpoint selection has been performed.

#### Experimental controls

Systems B, C, F and G will reuse the same five trained PPO members within each ensemble replicate.

The first member of each ensemble remains the predesignated single-policy comparator, system A.

No successfully completed member will be replaced based on subsequent evaluation performance.

The five ensembles remain disjoint in training-seed membership.

#### Outstanding training diagnostics

- Individual member training runtime: [PENDING].
- Combined worker training runtime: [PENDING].
- Batch wall-clock duration: [PENDING].
- Between-member training throughput variation: [PENDING].
- Completed training episode counts: [PENDING].
- Short training episode counts: [PENDING].
- Unfinished training transition accounting: [PENDING].
- Empirical training patient and scenario exposure audit: [PENDING].
- Training learning-curve analysis: [PENDING].

#### Interpretation

The main independent ensemble-training stage is complete.

Successful training and provenance verification establish that the planned learned-policy ensemble population has been produced under the frozen experimental configuration.

They do not establish that the resulting ensembles achieve adequate glucose regulation or that their disagreement scores are informative.

The original baseline competence limitations remain applicable.

The next experimental stage will evaluate the frozen ensembles on validation adults to characterise disagreement distributions and calibrate intervention-selection thresholds.

No further PPO training, reward modification or baseline selection is planned.

EXP-1 independent training: COMPLETE.

EXP-2 validation-only calibration: [PENDING RUN].

EXP-3 held-out population-shift evaluation: [PENDING RUN].

All outcomes remain restricted to virtual-patient simulation.

### EXP-1 — Final training statistics and data-exposure audit (14 December 2026)

#### Computational provenance

Completed the post-training audit of all 25 independently trained PPO policies.

Batch identifier:

`20261213T155508713032Z`

Training commit:

`1048c789ff019f890f27c28e5fba896af1fe0677`

Master configuration SHA-256:

`cd2abe6dc503f436918247374dc98cfb8475145361c7f89d7af7803450a2ce1e`

Three concurrent training workers were used. Every model completed its first training attempt.

| Statistic | Observed value |
|---|---:|
| Total actual transitions | 6297600 |
| Combined worker training time (hours) | 21.072057730694457 |
| Mean throughput (transitions/s) | 83.242189 |
| Throughput SD (transitions/s) | 4.978781 |
| Median throughput (transitions/s) | 82.338492 |
| Minimum throughput (transitions/s) | 80.848425 |
| Maximum throughput (transitions/s) | 106.981315 |

Combined worker training time is the sum of individual model training runtimes, not elapsed batch wall-clock duration.

Exact batch wall-clock duration: [PENDING].

All models received identical transition budgets.

#### Individual training outcomes

| Seed | Training runtime (s) | Throughput (transitions/s) | Recorded episodes | Short episodes | Mean return | Final 100 episode mean return |
|---|---:|---:|---:|---:|---:|---:|
| 1001 | 3034.4622 | 83.0144 | 525 | 2 | -41.6163 | -36.8643 |
| 1002 | 3071.6613 | 82.0090 | 544 | 78 | -58.0467 | -48.9110 |
| 1003 | 3055.9418 | 82.4309 | 525 | 2 | -39.9235 | -46.4157 |
| 1004 | 3053.9299 | 82.4852 | 524 | 0 | -27.4899 | -28.3185 |
| 1005 | 3084.3937 | 81.6705 | 524 | 0 | -34.6643 | -34.0734 |
| 1006 | 3066.2937 | 82.1526 | 524 | 0 | -34.8956 | -27.4725 |
| 1007 | 3075.1963 | 81.9148 | 524 | 0 | -29.5229 | -29.1426 |
| 1008 | 3053.3536 | 82.5008 | 524 | 0 | -28.5813 | -30.5857 |
| 1009 | 3028.3070 | 83.1831 | 524 | 0 | -28.6902 | -26.4971 |
| 1010 | 3104.1244 | 81.1514 | 524 | 0 | -31.0251 | -26.2704 |
| 1011 | 3059.3711 | 82.3385 | 524 | 0 | -33.9706 | -33.8075 |
| 1012 | 3063.4872 | 82.2279 | 524 | 0 | -33.6079 | -27.6763 |
| 1013 | 3048.1609 | 82.6413 | 524 | 0 | -28.2867 | -24.6102 |
| 1014 | 3046.1503 | 82.6959 | 524 | 0 | -27.6853 | -25.0569 |
| 1015 | 3073.9066 | 81.9491 | 524 | 0 | -27.3454 | -27.0346 |
| 1016 | 3025.7970 | 83.2521 | 524 | 0 | -32.9958 | -25.9000 |
| 1017 | 3064.0620 | 82.2124 | 524 | 0 | -31.5133 | -36.2547 |
| 1018 | 3043.8772 | 82.7576 | 524 | 0 | -28.4536 | -24.3091 |
| 1019 | 3085.3253 | 81.6458 | 525 | 3 | -55.9468 | -65.5864 |
| 1020 | 3053.2553 | 82.5034 | 524 | 0 | -31.1027 | -25.6525 |
| 1021 | 3046.4589 | 82.6875 | 525 | 3 | -40.0635 | -54.9360 |
| 1022 | 3115.7564 | 80.8484 | 524 | 0 | -28.8234 | -25.3181 |
| 1023 | 3079.4057 | 81.8028 | 524 | 0 | -35.7933 | -33.7562 |
| 1024 | 3072.0761 | 81.9980 | 524 | 0 | -30.9131 | -26.4714 |
| 1025 | 2354.6542 | 106.9813 | 524 | 0 | -30.9768 | -30.0942 |

Values are reproduced from the submitted training-monitor and runtime aggregates.

#### Training episode accounting

| Quantity | Count |
|---|---:|
| Recorded completed episodes | 13124 |
| Short completed episodes | 88 |
| Full-length completed episodes | 13036 |
| Transitions within recorded completed episodes | 6288917 |
| Unfinished episode transitions | 8683 |
| Total training transitions | 6297600 |

The recorded short-episode percentage was 0.6705272782688205%.

Five of the 25 members recorded episodes shorter than the planned 480-decision horizon.

Seed 1002, corresponding to E01 M02, recorded 78 short episodes across 544 completed episodes.

This represents approximately 14.34% of that member's recorded episodes and 88.64% of all recorded short episodes across the 25 policies.

The concentration of short episodes demonstrates substantial heterogeneity in training histories.

It does not establish that the corresponding final policy performs poorly on validation patients, nor that its ensemble produces informative disagreement.

All successfully trained members remain included in their original ensemble assignments. No member has been removed, replaced or retrained on the basis of its training performance.

The training monitor does not establish the exact causes of short episodes or capture physiological termination occurring at precisely the intended horizon.

Unfinished transitions belong to episodes that had not completed when the training budget was exhausted and are not classified as physiological failures.

#### Descriptive training-return assessment

Calculated from the rounded per-member training-monitor aggregates:

- Member-equal whole-training mean return: approximately -34.0774.
- Member-equal mean return over the final 100 completed episodes: approximately -32.8406.
- Members with higher final-100 mean return than their whole-training mean: 19 of 25.
- Members with lower final-100 mean return: 6 of 25.

These comparisons are descriptive. The whole-training mean includes the final 100 episodes, and the comparison does not establish convergence, improvement over the initial checkpoint or generalisation.

#### Empirical training-population audit

| Training patient | Recorded completed episodes |
|---|---:|
| adult#001 | 2163 |
| adult#002 | 2216 |
| adult#006 | 2177 |
| adult#007 | 2244 |
| adult#009 | 2200 |
| adult#010 | 2124 |
| Total | 13124 |

Every independently trained member encountered all six assigned training adults.

The recorded scenario master-seed range was 100001–109999.

All recorded master seeds belonged to the permitted training scenario bank.

The training population and scenario audit passed.

No validation patient, held-out patient or out-of-partition scenario was identified in the recorded completed training episodes.

The empirical monitor audit does not necessarily cover unfinished episodes or diagnostic resets. Environment-level partition-enforcement tests provide additional evidence of separation.

#### Repository provenance

The completed checkpoint index and preceding EXP-1 research-log entry were committed and pushed successfully under:

`6b560db` — Record verified completion of 25 independent PPO ensemble members.

The authoritative checkpoint manifest remains:

`results/processed/EXP-1/checkpoint_index.json`

#### EXP-1 conclusion

The independent training experiment is complete.

The frozen model population consists of five disjoint ensembles, each containing five independently trained PPO policies.

The original learned-policy competence limitations remain applicable.

The observed variability in training performance provides further justification for retaining independent ensemble replication, but does not validate the disagreement statistic.

No further policy training or outcome-based checkpoint selection is planned.

EXP-2 validation score collection and gate calibration remain pending.

No held-out evaluation has been performed.

## EXP-2A: Ungated validation score collection

### Objective

Characterise action disagreement and observable-risk score distributions for the five frozen independent PPO ensembles.

Generate candidate gate thresholds without using held-out patients, test scenarios or outcome-based model selection.

### Validation design

Use all five independent EXP-1 ensembles.

Validation population: adult#004 and adult#005.

Scenario master seeds: 200000–200009.

Gymnasium seed: 42.

Episode horizon: 1440 minutes.

Controller: system B, ungated ensemble mean.

Total planned episodes: 100.

Maximum planned simulator decisions: 48000.

All learned checkpoints remain frozen.

### Score definitions

Disagreement score: sample standard deviation of bounded deterministic member predictions in the normalised action space, using ddof=1.

Observable-risk score: -100 times the current observable CGM feature at observation index zero.

Both scores are calculated using the pre-action observation.

Diagnostic simulated BG and subsequent outcomes are not used to calculate either score.

### Candidate threshold selection

Nominal deferral targets: 5%, 10% and 20%.

Primary nominal deferral target: 10%.

Thresholds are calibrated separately for each independent ensemble.

Each validation patient receives equal total weight.

Each scenario receives equal weight within each patient.

Each completed decision receives equal weight within its corresponding episode.

Candidate thresholds are calculated using the weighted empirical inverse cumulative distribution at one minus the nominal deferral fraction.

The implemented gate uses a strict greater-than comparison.

Scores equal to the threshold do not trigger deferral.

The empirical weighted exceedance rate is recorded separately from the nominal target.

Threshold ties are not resolved by outcome-based selection.

### Interpretation and subsequent calibration

Ungated score exceedance rates are not guaranteed closed-loop deferral rates.

Reference interventions may change subsequent observations and score distributions.

Candidate thresholds will therefore undergo validation-only closed-loop assessment during EXP-2B.

The operating-point selection rule and realised-rate comparison procedure must be documented before the corresponding gated evaluation.

No test outcomes, patients or scenarios may be used to adjust thresholds.

### Reproducibility

Configuration: `configs/exp_2a_validation_scores.json`.

Implementation: `scripts/collect_validation_scores.py`.

Unit tests: `tests/test_validation_scores.py`.

Model source: verified `results/processed/EXP-1/checkpoint_index.json`.

Output directory: `results/raw/EXP-2/score_collection/`.

Store complete episode metrics, step-level observations, score distributions, checkpoint provenance, candidate thresholds, runtime and completion status.

Results: [PENDING RUN: EXP-2A].

### EXP-2A — Ungated validation score collection completed (14 December 2026)

#### Execution and provenance

Executed:

`python -m scripts.collect_validation_scores --config configs\exp_2a_validation_scores.json`

Evaluation ID:

`20261214T133831811935Z`

Output directory:

`results/raw/EXP-2/score_collection/20261214T133831811935Z/`

All 25 EXP-1 checkpoints passed the repeated training-provenance verification and were successfully loaded into their assigned ensembles.

All learned models remained frozen.

| Parameter | Observed value |
|---|---:|
| Independent ensembles | 5 |
| Members per ensemble | 5 |
| Validation patients | 2 |
| Scenarios per patient | 10 |
| Completed evaluation episodes | 100 |
| Simulator decisions | 48000 |
| Physiological terminations | 0 |
| Candidate thresholds generated | 30 |
| Evaluation runtime (s) | 921.467279799981 |
| Derived evaluation throughput (decisions/s) | 52.0908 |

All episodes completed the full 480-decision simulation horizon.

#### Ungated ensemble outcomes

| Ensemble | TIR (%) | TBR70 (%) | TBR54 (%) | TAR180 (%) | TAR250 (%) |
|---|---:|---:|---:|---:|---:|
| E01 | 62.6354 | 33.2813 | 25.4896 | 4.0833 | 0.0000 |
| E02 | 66.5833 | 26.2292 | 18.4063 | 7.1875 | 0.0729 |
| E03 | 68.2917 | 23.7188 | 16.0000 | 7.9896 | 0.2396 |
| E04 | 66.8333 | 27.9167 | 19.9375 | 5.2500 | 0.0000 |
| E05 | 65.7917 | 29.9167 | 21.5417 | 4.2917 | 0.0000 |
| Mean | 66.0271 | 28.2125 | 20.2750 | 5.7604 | 0.0625 |
| Between-ensemble SD | 2.1004 | 3.6336 | 3.5594 | 1.7490 | 0.1039 |

Between-ensemble standard deviations use ddof=1.

The mean validation TBR70 remained substantial despite ensemble averaging.

#### Patient-dependent outcomes

| Ensemble | adult#004 TBR70 (%) | adult#005 TBR70 (%) |
|---|---:|---:|
| E01 | 66.5625 | 0.0000 |
| E02 | 52.4583 | 0.0000 |
| E03 | 47.4375 | 0.0000 |
| E04 | 55.8333 | 0.0000 |
| E05 | 59.8333 | 0.0000 |
| Mean | 56.4250 | 0.0000 |

All observed hypoglycaemic exposure occurred on adult#004.

This persistent patient-dependent weakness was present across all five independently trained ensembles.

Ensemble averaging therefore did not eliminate the underlying shared control limitation.

This does not establish whether disagreement provides useful intervention-allocation information. Closed-loop gated comparisons remain necessary.

#### Disagreement threshold candidates

| Ensemble | Nominal 5% threshold | Nominal 10% threshold | Nominal 20% threshold |
|---|---:|---:|---:|
| E01 | 0.33126353997540947 | 0.3291263867620417 | 0.3146044462575859 |
| E02 | 0.12530081954246272 | 0.12301595555863876 | 0.11657765629641978 |
| E03 | 0.23048461819901173 | 0.2193658249896724 | 0.2034960033799558 |
| E04 | 0.23213364698475444 | 0.22572797902056677 | 0.21605669441801367 |
| E05 | 0.29306432317797027 | 0.2925031473288913 | 0.2875402929396689 |

All disagreement candidates achieved their nominal ungated exceedance rates except the E01 5% candidate, which achieved 4.989583333333334%.

The substantial variation in score ranges and threshold values supports the predeclared ensemble-specific calibration procedure.

These exceedance rates were calculated on ungated trajectories and do not represent realised closed-loop intervention rates.

#### Observable-risk threshold ties

The observed maximum observable-risk score was identical across all five ensembles:

-38.999998569488525.

This corresponds to an observable CGM feature representing approximately 39 mg/dL.

The repeated maximum is consistent with lower-limit sensor clipping or saturation. Exact source-level confirmation: [VERIFY].

Observed ungated exceedance rates:

| Ensemble | Nominal 5% | Nominal 10% | Nominal 20% |
|---|---:|---:|---:|
| E01 | 0% | 0% | 20% |
| E02 | 0% | 10% | 20% |
| E03 | 0% | 10% | 20% |
| E04 | 0% | 10% | 20% |
| E05 | 0% | 0% | 20% |

The zero-exceedance candidates occurred because the weighted empirical inverse CDF selected the maximum observed score.

Under the frozen strict greater-than gate rule, observations exactly equal to the threshold do not trigger reference selection.

The observed ties therefore prevent some nominal intervention rates from being achieved using the original threshold candidates.

This is a limitation of the discretised or saturated observable score distribution, rather than evidence of incorrect threshold execution.

#### Proposed closed-loop calibration refinement

Preserve all original candidate thresholds and the strict greater-than decision rule.

Deduplicate identical threshold values within each ensemble and gate type.

Where the maximum-score quantile produces zero exceedance, introduce one additional threshold equal to the next representable floating-point value below the maximum observed score.

This brackets the tied score mass without modifying the existing gate implementation.

The additional candidate is introduced before closed-loop calibration and must be selected using intervention rates only.

No glucose outcome will be used to choose among calibration candidates.

#### Raw evidence

- `episodes.csv`
- `steps.csv`
- `ensemble_summary.csv`
- `candidate_thresholds.csv`
- `summary.json`
- `provenance.json`
- `status.json`

All files are retained under the recorded EXP-2A evaluation directory.

EXP-2A mathematical unit tests and complete local regression test counts: 171.

EXP-2B closed-loop calibration results: [PENDING RUN].

No held-out patient or test scenario has been evaluated.

### EXP-2B — Validation-only closed-loop gate calibration completed (14 December 2026)

#### Execution and provenance

Evaluation ID:

`20261214T145137767591Z`

Output directory:

`results/raw/EXP-2/gate_calibration/20261214T145137767591Z/`

The closed-loop calibration experiment used all five independently trained EXP-1 ensembles and the previously specified validation population and scenarios.

All trained checkpoints remained frozen.

| Parameter | Observed value |
|---|---:|
| Independent ensembles | 5 |
| Calibration candidates | 48 |
| Episodes per candidate | 20 |
| Total evaluation episodes | 960 |
| Simulator decisions | 460800 |
| Physiological terminations | 0 |
| Mean completion (%) | 100 |
| Selected operating-point records | 45 |
| Runtime (s) | 7523.815746699984 |
| Derived throughput (decisions/s) | 61.2455 |

The final status file reported `completed`.

All 48 candidate summaries contained the expected episode and decision counts.

Effective action-change rates equalled deferral rates in every candidate summary.

All missing-horizon sensitivity bounds were identical to their corresponding observed percentages.

Exact evaluation commit and configuration hashes are retained in the run provenance file and remain to be transcribed into this entry.

Local EXP-2B regression test count and runtime: [VERIFY].

#### Primary operating-point outcomes

The primary nominal intervention target remained 10%.

The selected operating points were determined using the predeclared rate-only selection procedure.

Results below are calculated with equal weighting of the five independent ensembles.

| Metric | B: Ungated | C: Disagreement | F: Random | G: Observable risk |
|---|---:|---:|---:|---:|
| Deferral rate (%) | 0.0000 | 9.5729 | 10.0479 | 9.7750 |
| TBR70 (%) | 28.2125 | 27.7042 | 27.3500 | 28.9104 |
| TBR54 (%) | 20.2750 | 19.7625 | 19.0667 | 21.7333 |
| TIR (%) | 66.0271 | 65.8167 | 66.4917 | 65.1125 |
| TAR180 (%) | 5.7604 | 6.4792 | 6.1583 | 5.9771 |
| TAR250 (%) | 0.0625 | 0.0667 | 0.0979 | 0.0625 |
| Completion (%) | 100.0000 | 100.0000 | 100.0000 | 100.0000 |

Ungated system B outcomes are taken from the matched EXP-2A validation evaluation.

#### Primary TBR70 contrasts

| Contrast | Mean difference (percentage points) |
|---|---:|
| C minus B | -0.5083 |
| F minus B | -0.8625 |
| G minus B | +0.6979 |
| C minus F | +0.3542 |
| C minus G | -1.2063 |

Negative differences indicate lower TBR70 for the first named system.

Disagreement-guided deferral produced a modest average reduction in TBR70 relative to the ungated ensemble.

Random deferral produced a larger average reduction.

The observed primary C-minus-F contrast therefore did not support the hypothesised direction of benefit.

These are descriptive validation outcomes and do not establish statistical superiority or absence of an effect under held-out population shift.

#### Independent ensemble results at the primary operating point

| Ensemble | C deferral (%) | F deferral (%) | G deferral (%) | C TBR70 (%) | F TBR70 (%) | C-F TBR70 (pp) |
|---|---:|---:|---:|---:|---:|---:|
| E01 | 9.2500 | 10.5000 | 12.3958 | 32.8542 | 32.1563 | +0.6979 |
| E02 | 7.9375 | 9.6979 | 7.2917 | 26.3229 | 25.6250 | +0.6979 |
| E03 | 9.7188 | 9.8854 | 9.4792 | 25.5208 | 22.6667 | +2.8542 |
| E04 | 12.9583 | 10.2708 | 9.5833 | 25.4479 | 27.0521 | -1.6042 |
| E05 | 8.0000 | 9.8854 | 10.1250 | 28.3750 | 29.2500 | -0.8750 |

Mean paired C-minus-F contrast: +0.354166666666667 pp.

Between-ensemble sample SD of the paired contrast: 1.719901760558498 pp.

Two of five ensembles numerically favoured disagreement-guided deferral, whereas three favoured random deferral.

E03 exhibited a substantial numerical disadvantage for disagreement despite closely comparable intervention rates.

E04 exhibited a numerical advantage for disagreement but also a higher intervention frequency.

E05 exhibited a numerical advantage for disagreement despite a lower intervention frequency.

All ensembles remain included in their original assignments.

#### Validation intervention-rate feasibility

The predeclared absolute feasibility tolerance was 2 percentage points.

| Nominal intervention target | Disagreement target achieved | Random matched to disagreement | Observable risk matched to disagreement |
|---|---:|---:|---:|
| 5% | 5/5 | 5/5 | 1/5 |
| 10% | 3/5 | 4/5 | 2/5 |
| 20% | 0/5 | 0/5 | 2/5 |

At the primary nominal operating point, the mean disagreement intervention rate was 9.5729%, and the mean random intervention rate was 10.0479%.

The signed aggregate rate difference was -0.4750 pp.

However, the aggregate rate difference concealed ensemble-specific mismatches.

E04 failed the primary random-comparator rate-matching criterion.

Only E03 simultaneously achieved the nominal disagreement target and matched both comparator intervention rates within the specified tolerance.

The calibration procedure therefore achieved partial rather than complete intervention-rate matching.

The tolerance is an engineering feasibility criterion and does not constitute a statistical equivalence margin.

#### Selected operating-point performance across nominal targets

| Nominal target | C realised rate (%) | F realised rate (%) | G realised rate (%) | C TBR70 (%) | F TBR70 (%) | G TBR70 (%) |
|---|---:|---:|---:|---:|---:|---:|
| 5% | 5.2167 | 5.0875 | 6.1229 | 27.6333 | 27.4812 | 28.6354 |
| 10% | 9.5729 | 10.0479 | 9.7750 | 27.7042 | 27.3500 | 28.9104 |
| 20% | 19.7083 | 20.2083 | 19.3021 | 27.4688 | 25.7250 | 29.1979 |

| Nominal target | C-B TBR70 (pp) | C-F TBR70 (pp) | C-G TBR70 (pp) |
|---|---:|---:|---:|
| 5% | -0.5792 | +0.1521 | -1.0021 |
| 10% | -0.5083 | +0.3542 | -1.2063 |
| 20% | -0.7438 | +1.7438 | -1.7292 |

Disagreement-guided deferral did not produce a lower ensemble-equal mean TBR70 than random deferral at any selected nominal operating point.

The selected 20% operating points exhibited particularly poor per-ensemble rate-matching feasibility.

At the 20% operating point, mean TBR54 was 17.7208% for disagreement and 17.3083% for random deferral, compared with 20.2750% under the ungated ensemble.

These observations indicate that intervention effects on severe hypoglycaemia and total hypoglycaemic exposure need not follow identical patterns.

#### Observable-risk threshold-tie refinement

The additional maximum-score bracket candidate successfully produced nonzero intervention rates for all five ensembles.

| Ensemble | Original maximum-score threshold deferral (%) | Bracket candidate deferral (%) |
|---|---:|---:|
| E01 | 0.0000 | 12.3958 |
| E02 | 0.0000 | 7.2917 |
| E03 | 0.0000 | 4.8438 |
| E04 | 0.0000 | 8.3542 |
| E05 | 0.0000 | 10.1250 |

The strict greater-than gate rule remained unchanged.

The additional threshold bracket resolved exclusion of the maximum-score observations but did not provide access to arbitrary intermediate intervention rates.

The tied observable-risk score mass consequently remains a limitation of deterministic threshold calibration.

Exact inherited sensor-clipping source verification: [VERIFY].

#### Interpretation

The validation results provide weak preliminary evidence of benefit from disagreement-guided intervention relative to ungated ensemble control.

However, the primary disagreement-versus-random contrast does not support the proposed direction of benefit.

Disagreement-guided deferral numerically outperformed the observable-risk comparator in ensemble-equal mean TBR70 at the selected operating points, but substantial intervention-rate mismatches limit attribution to the allocation strategy.

The results may reflect shared policy errors, insufficient informativeness of deterministic action disagreement, delayed physiological effects or differences in intervention timing.

These remain candidate explanations requiring further analysis.

Validation performance must not be interpreted as held-out generalisation evidence.

#### Recommended final calibration decision

Retain the original 10% primary nominal operating point.

Retain all five ensemble replicates and all original trained members.

Preserve the existing validation-derived thresholds and random probabilities.

Do not select new primary operating points using the observed glucose outcomes.

Use the existing finite candidate grid for the planned secondary descriptive common-support intervention-rate analysis.

Report unsuccessful intervention-rate matching explicitly.

No further baseline training or outcome-driven gate optimisation is proposed.

Final adoption of the held-out evaluation and analysis protocol remains pending.

#### Evidence files

- `candidates.json`
- `candidate_summary.csv`
- `operating_points.csv`
- `operating_points.json`
- `episodes.csv`
- `steps.csv`
- `summary.json`
- `status.json`
- `provenance.json`

EXP-2B closed-loop calibration: COMPLETE.

EXP-2C held-out evaluation protocol freeze: PENDING.

EXP-3 held-out population-shift evaluation: PENDING.

No held-out evaluation has been performed.

### EXP-5A — Exploratory reference-controller action-authority ablation (15 December 2026)

#### Objective

Investigate whether unequal simulator action authority contributes to the substantial performance difference between the learned PPO policies and inherited reference controller.

This diagnostic was introduced after the main held-out evaluation and is therefore classified as exploratory, post-hoc analysis.

#### Experimental design

Six training adults and five training scenario master seeds (100000–100004) were evaluated under three reference-controller variants.

Each condition contained 30 matched episodes, giving 90 episodes overall.

Conditions:

- Original inherited basal-bolus reference controller.
- Reference controller with bolus contribution removed.
- Reference controller with combined requested basal and bolus rate capped at 0.1 U/min and delivered through the basal channel.

Patient-specific reference parameters and permitted meal information remained available in all conditions.

#### Results

| Condition | TIR (%) | TBR70 (%) | TAR180 (%) | Completion (%) |
|---|---:|---:|---:|---:|
| Original reference | 95.791667 | 0.402778 | 3.805556 | 100 |
| No bolus | 40.159722 | 0.000000 | 59.840278 | 100 |
| Combined rate capped at 0.1 U/min | 41.277778 | 0.000000 | 58.722222 | 100 |

Removing bolus delivery reduced mean TIR by 55.631945 percentage points.

Imposing the learned action-rate cap reduced mean TIR by 54.513889 percentage points.

All conditions achieved full episode completion.

#### Interpretation

The inherited reference controller's performance was highly sensitive to restriction of its action authority.

The frozen learned-policy action range therefore represents a substantial asymmetry in direct comparisons against the unrestricted reference.

The diagnostic does not establish that increasing the PPO action range would improve learned-policy performance.

The restricted reference exhibited increased hyperglycaemic exposure, whereas previously observed learned-policy failures included substantial hypoglycaemic exposure. These findings indicate that action restriction alone cannot explain all learned-policy failure modes.

Comparisons between disagreement, random and observable-risk deferral retain identical reference-controller access.

No frozen main-study policies, configurations or held-out results were modified.

#### Evidence

Run ID: `20261215T120711178342Z`

Raw episode results:

`results/raw/EXP-0/action_cap_diagnostic/20261215T120711178342Z/episodes.csv`

Diagnostic script path: [PENDING].

Execution commit: [PENDING].

Exact resolved environment configuration and hashes: [PENDING].

Runtime and software provenance: [PENDING].

The diagnostic remains restricted to virtual-patient simulation.

### EXP-5B — Exploratory PPO action-range sensitivity (15 December 2026)

Following EXP-5A, which demonstrated substantial deterioration of reference-controller performance under the learned-policy action-rate restriction, conduct a bounded exploratory PPO retraining experiment.

Three training seeds are selected by predefined member identity: 1001, 1006 and 1011, corresponding to E01_M01, E02_M01 and E03_M01 respectively.

Changes relative to the frozen EXP-1 learning configuration:

- Maximum learned simulator action rate: 0.1 to 0.3 U/min.
- Initial Gaussian log standard deviation: -1.0 to -2.3.

All other learning hyperparameters, observation features, reward settings, patient assignments and transition budgets remain unchanged.

Each policy is trained from random initialisation for 250000 requested transitions.

The proposed configuration approximately preserves the initial exploration scale in simulator action units, reducing its theoretical pre-clipping standard deviation from 0.01839 to 0.01504 U/min.

However, the nominal initial action midpoint increases from 0.05 to 0.15 U/min because the actor initial-action-rate setting remains unchanged.

Consequently, this experiment investigates the combined configuration change rather than isolating the causal effect of action-range expansion.

Evaluation uses the original validation adults and matched validation scenario seeds only.

Compare all three new final checkpoints against their corresponding original EXP-1 checkpoints.

Report TIR, TBR70, TBR54, TAR180, TAR250, episode completion, physiological termination and action saturation.

No favourable seed selection or intermediate checkpoint selection is permitted.

This experiment was introduced after held-out evaluation and is classified as exploratory and post-hoc. The original EXP-1, EXP-2 and EXP-3 results remain unchanged.

Results: [PENDING RUN: EXP-5B].

### EXP-5B — Exploratory PPO action-range sensitivity completed (15 December 2026)

#### Execution

Three independently trained PPO policies were compared against the original EXP-1 policies with matched training seeds 1001, 1006 and 1011.

The expanded configuration changed the maximum learned action rate from 0.1 to 0.3 U/min and the initial Gaussian log standard deviation from -1.0 to -2.3.

The nominal initial action midpoint increased from 0.05 to 0.15 U/min.

All other learning configuration parameters were retained.

The comparison script audited the matched training configurations and completed checkpoint status before evaluation.

Each model was evaluated on the two original validation adults and ten matched scenarios per patient.

There were 60 final-policy evaluation episodes per configuration.

#### Final-policy results

| Metric | Original | Expanded |
|---|---:|---:|
| TIR (%) | 62.7257 | 51.1991 |
| TBR70 (%) | 29.7222 | 48.8009 |
| TBR54 (%) | 21.4583 | 42.2080 |
| TAR180 (%) | 7.5521 | 0.0000 |
| TAR250 (%) | 0.0000 | 0.0000 |
| Physiological termination (%) | 0.0000 | 100.0000 |
| Horizon completion (%) | 100.0000 | 19.7222 |
| Total insulin per observed episode (U) | 64.4978 | 45.1616 |
| Cumulative reward | -48.6951 | -112.8316 |
| Upper action saturation (%) | 0.0000 | 0.0000 |
| Lower action saturation (%) | 0.0000 | 0.0000 |

The glucose-range percentages are conditional on observed intervals.

All 60 expanded-policy evaluation episodes terminated physiologically. None of the 60 original-policy episodes terminated.

#### Matched seed differences

Expanded minus original:

| Seed | TIR (pp) | TBR70 (pp) | TBR54 (pp) | Completion (pp) |
|---|---:|---:|---:|---:|
| 1001 | -15.2402 | +20.5007 | +21.7704 | -80.1042 |
| 1006 | -12.0611 | +18.7486 | +20.8280 | -80.2917 |
| 1011 | -7.2784 | +17.9868 | +19.6506 | -80.4375 |

All three expanded policies exhibited worse observed TIR, TBR70, TBR54 and episode completion.

All expanded initial PPO and random-policy evaluations also exhibited 100% physiological termination.

Training did not restore full-horizon operation.

#### Action saturation

Neither the original nor expanded final PPO policies exhibited observed action-boundary saturation within the numerical tolerance of 1e-7 U/min.

This weakens the explanation that direct clipping of the learned policies was primarily responsible for poor baseline control.

The finding does not establish that the original action space was adequate for an optimal policy.

#### Interpretation

The expanded configuration failed to improve PPO control and instead produced substantially greater hypoglycaemic exposure and physiological termination.

Although EXP-5A demonstrated that the original action restriction materially reduced reference-controller performance, simply increasing the learned action range did not resolve the PPO baseline's weaknesses.

The expanded configuration also changed the physical action initialisation and exploration distribution. Their individual causal effects cannot be isolated from this experiment.

The poor expanded initial-policy outcomes are consistent with an unfavourable initial action regime, but do not establish it as the sole failure mechanism.

The absence of observed hyperglycaemia in the expanded configuration must not be interpreted as improved regulation because approximately 80% of the planned episode horizon was missing.

#### Evidence

Processed results:

`results/processed/EXP-5B/20261215T154120246898Z/`

Training runs:

- Seed 1001: `20261215T122904971212Z`
- Seed 1006: `20261215T122918070902Z`
- Seed 1011: `20261215T122927978837Z`

Comparison implementation:

`scripts/compare_action_ranges.py`

Recorded training runtime and additional action-rate analysis: [PENDING AUDIT].

#### Decision

Reject the expanded configuration.

Retain the original frozen main-study checkpoints and all original held-out outcomes.

Do not perform further PPO hyperparameter tuning within the current coursework investigation.

EXP-5B remains an exploratory post-hoc sensitivity experiment, restricted to the development population.

Return to the prespecified EXP-4 statistical and mechanistic analyses.

### EXP-3 — Completed held-out evaluation audit (15 December 2026)

The frozen held-out evaluation completed all 59 planned jobs.

Evaluation commit:

`d312898cf6b9606e7fa133319f2cfc61202167e0`

Evaluation index:

`results/processed/EXP-3/evaluation_index.json`

| Quantity | Recorded value |
|---|---:|
| Evaluation jobs | 59 |
| Evaluation episodes | 12980 |
| Maximum planned decisions | 6230400 |
| Realised decisions | 4086029 |
| Physiological terminations | 7059 |
| Missing planned decisions | 2144371 |
| Realised decision coverage (%) | 65.5821 |
| Pooled termination rate (%) | 54.3837 |
| Sum of worker runtimes (s) | 52836.25822419996 |

The pooled termination rate describes the complete candidate sweep and is not the failure probability of a single controller.

All planned evaluation jobs are present in the verified evaluation index.

Early physiological termination substantially reduced observed simulation duration, particularly in the child cohort.

Consequently, observed glucose-range metrics require interpretation alongside episode completion, termination and full-horizon sensitivity bounds.

The original held-out evaluation is complete and must remain immutable.

### EXP-4A — Primary statistical analysis completed (15 December 2026)

Implementation:

`scripts/analyse_heldout.py`

Processed results:

`results/processed/EXP-4/primary/20261215T150439276023Z/`

The episode-level integrity checks passed.

The constant-effect bootstrap test passed.

The bootstrap reproducibility test passed.

Primary comparisons use the nominal 10% operating points selected on validation, not thresholds selected on held-out outcomes.

The crossed bootstrap uses 10000 replicates, seed 730077, independent patient and ensemble resampling and a fixed scenario bank.

The two held-out adults are reported descriptively.

#### Primary C−F results

| Cohort | TBR70 difference (pp) | Bootstrap lower | Bootstrap upper | Deferral difference (pp) | Termination difference (pp) | Completion difference (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Adult | +3.2714 | N/A | N/A | -3.9624 | +1.0 | -0.3812 |
| Adolescent | +1.4896 | -0.9529 | +3.8785 | +3.7504 | +4.2 | +0.7275 |
| Child | -0.4629 | -4.6469 | +2.8268 | +11.1602 | +0.2 | +3.6917 |

Negative TBR70 contrasts favour disagreement.

The adolescent and child bootstrap intervals span zero.

The disagreement gate intervenes substantially more frequently than random selection in the shifted cohorts, particularly children.

#### Extreme missing-horizon sensitivity bounds

| Cohort | Lower C−F TBR70 difference (pp) | Upper C−F TBR70 difference (pp) |
|---|---:|---:|
| Adult | +2.9979 | +3.4625 |
| Adolescent | -13.4154 | +16.3846 |
| Child | -62.4337 | +63.6671 |

These bounds represent extreme assumptions concerning unobserved post-termination intervals. They are not statistical confidence intervals.

The particularly wide child bounds substantially limit inference based on observed TBR70.

#### Realised intervention rates

| Cohort | Disagreement (%) | Random (%) | Observable risk (%) |
|---|---:|---:|---:|
| Adult | 6.2289 | 10.1913 | 4.0896 |
| Adolescent | 13.6370 | 9.8866 | 16.3410 |
| Child | 21.1215 | 9.9613 | 37.5277 |

The frozen nominal intervention targets do not maintain equivalent realised rates under population shift.

The original directional superiority hypothesis is not convincingly supported by the primary frozen-policy comparisons.

These results do not establish equivalence or general ineffectiveness of disagreement-guided allocation.

EXP-4A: COMPLETE.

### EXP-4B — Descriptive realised-rate matching completed (15 December 2026)

Implementation:

`scripts/analyse_rate_matching.py`

Processed results:

`results/processed/EXP-4/rate_matching/20261215T155626380054Z/`

The analysis performs piecewise linear interpolation within each ensemble/cohort comparator's measured realised-rate support.

Interpolation requires a strictly increasing realised-rate relationship across ordered comparator settings.

Extrapolation and ambiguous duplicate or nonmonotonic rate relationships are prohibited.

Total attempted matches: 90.

Primary attempted matches: 30.

#### Primary matched results

| Cohort | Contrast | Matched ensembles | TBR70 difference (pp) | TBR54 difference (pp) | TIR difference (pp) | Termination difference (pp) | Completion difference (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| Adult | C−F | 2/5 | +2.7542 | +4.0997 | -1.8271 | +2.5000 | -0.9634 |
| Adolescent | C−F | 5/5 | +2.2124 | +1.1316 | -1.8300 | +6.0059 | -0.9605 |
| Child | C−F | 4/5 | -1.8753 | -1.4647 | +1.9647 | +0.8469 | -0.9659 |
| Adult | C−G | 4/5 | -1.4853 | -0.4915 | +1.2686 | +2.3184 | -0.4636 |
| Adolescent | C−G | 5/5 | -2.9790 | -1.4960 | +2.4094 | -1.8293 | -1.5271 |
| Child | C−G | 5/5 | -1.3052 | -1.0148 | +1.0816 | -3.9576 | +1.6106 |

The adolescent disagreement disadvantage relative to random deferral persists after interpolation, with all five independent ensembles contributing.

The child interpolated estimate favours disagreement among four matched ensembles. However, incomplete support, severe early termination and heterogeneous effects limit interpretation.

E02 in the child cohort achieved 36.0117% disagreement deferral at the primary operating point, outside its random comparator support.

All candidate-sweep matches:

| Cohort | Contrast | Matched | Outside support |
|---|---|---:|---:|
| Adult | C−F | 6 | 9 |
| Adult | C−G | 11 | 4 |
| Adolescent | C−F | 11 | 4 |
| Adolescent | C−G | 15 | 0 |
| Child | C−F | 9 | 6 |
| Child | C−G | 15 | 0 |

The interpolated estimates are descriptive and must not be interpreted as observed equal-budget interventions.

No held-out outcome was used to replace the validation-selected primary operating points.

Interpolation, extrapolation rejection and duplicate-rate rejection tests passed.

### EXP-4B — Final regression verification and evidence archival (15 December 2026)

Completed the outstanding nonmonotonic-rate rejection test for `interpolate_match()` in `scripts/analyse_rate_matching.py`.

Synthetic test inputs:

- Realised comparator intervention rates: [5, 15, 10].
- Corresponding outcome values: [30, 25, 20].
- Target intervention rate: 12.

Observed output:

```text
(None, 'nonmonotonic_or_duplicate')
PASS: nonmonotonic rates rejected
```

The function correctly rejects nonmonotonic realised-rate relationships rather than sorting the points and concealing the nonmonotonicity.

Together with the previously verified interpolation, duplicate-rate rejection and extrapolation rejection tests, this completes the outstanding EXP-4B regression verification.

No experimental results, operating points, checkpoints or analysis outputs were modified. No simulator execution or policy training was required.

Evidence archival:

- Processed experimental results: commit `84d671e`.
- Lightweight raw episode results and experimental training records: commit `244bfdc`.
- Both commits confirmed present in local `main` and `origin/main`.
- Complete external experimental archive verification: [PENDING].

EXP-4B status: complete.

Next experiment: EXP-4C — disagreement informativeness using existing ungated ensemble trajectories.

EXP-4B analysis: COMPLETE.

Final test and Git commit: [PENDING].

### EXP-5A — Reference action-authority diagnostic (record if not already present)

This exploratory diagnostic was introduced after the main held-out evaluation.

Six training adults and five training scenarios were evaluated under three reference-controller variants.

Run:

`results/raw/EXP-0/action_cap_diagnostic/20261215T120711178342Z/episodes.csv`

| Variant | TIR (%) | TBR70 (%) | TAR180 (%) | Completion (%) |
|---|---:|---:|---:|---:|
| Original reference | 95.791667 | 0.402778 | 3.805556 | 100 |
| Bolus removed | 40.159722 | 0 | 59.840278 | 100 |
| Total requested rate capped at 0.1 U/min | 41.277778 | 0 | 58.722222 | 100 |

Removing bolus contribution reduced TIR by 55.631945 pp.

Imposing the learned-policy action cap reduced TIR by 54.513889 pp.

The experiment demonstrates substantial reference-controller sensitivity to available simulator action authority.

It does not establish that wider action authority would improve learned PPO control.

The diagnostic retained the reference controller's privileged information.

The exact script path, execution commit, resolved configuration, runtime and software provenance remain to be audited where recoverable.

### EXP-5B — Supplementary training and failure audit (15 December 2026)

This entry extends the previously recorded EXP-5B results.

All three expanded-action PPO training runs completed.

| Seed | Requested transitions | Actual transitions | Training runtime (s) | Steps/s |
|---|---:|---:|---:|---:|
| 1001 | 250000 | 251904 | 9284.086798 | 27.132879 |
| 1006 | 250000 | 251904 | 9146.962837 | 27.539633 |
| 1011 | 250000 | 251904 | 9289.745495 | 27.116351 |

Total actual training transitions: 755712.

Sum of worker training runtimes: 27720.795130 seconds (7.7002 worker-hours).

The substantially lower training throughput relative to the original EXP-1 runs is observed, but its cause has not been established.

#### Duration-normalised insulin exposure

| Metric | Original range | Expanded range |
|---|---:|---:|
| Mean applied rate (U/min) | 0.04479 | 0.15900 |
| Mean elapsed minutes | 1440.0 | 284.0 |
| Mean total insulin (U) | 64.49779 | 45.16158 |
| Mean final BG (mg/dL) | 88.29999 | 9.62561 |
| Mean minimum BG (mg/dL) | 55.73276 | 9.62561 |
| Mean maximum BG (mg/dL) | 181.99778 | 148.83064 |

Despite lower observed total insulin exposure, the expanded policies delivered approximately 3.55 times the original mean applied insulin rate.

The lower total exposure reflects substantially shorter episodes.

All 60 expanded final-policy validation episodes terminated physiologically.

#### Missing-horizon sensitivity

| Metric | Original | Expanded |
|---|---:|---:|
| Observed TBR70 (%) | 29.7222 | 48.8009 |
| TBR70 lower bound (%) | 29.7222 | 9.3819 |
| TBR70 upper bound (%) | 29.7222 | 89.6597 |
| Observed TIR (%) | 62.7257 | 51.1991 |
| TIR lower bound (%) | 62.7257 | 10.3403 |
| TIR upper bound (%) | 62.7257 | 90.6181 |

The expanded configuration exhibited substantial control failure and is rejected.

Its failure cannot be attributed uniquely to action-range expansion, because the initial physical action midpoint and exploration distribution also changed.

The original learned-policy action cap is a structural limitation relative to the reference, but the absence of observed exact-boundary saturation and the failure of EXP-5B weaken the explanation that direct clipping alone caused poor learned control.

Processed evidence:

`results/processed/EXP-5B/20261215T154120246898Z/`

### Development feasibility review and proposed recovery strategy (15 December 2026)

The original coursework task remains unchanged.

The published feasibility of RL glucose control does not establish the feasibility of the particular feedforward PPO configuration, action parameterisation, observation representation and training budget used in the current study.

The applied baseline failed the original competence gate. Proceeding to full ensemble evaluation despite this limitation is an acknowledged methodological deviation.

The existing main study remains complete and its negative results will be retained.

A bounded literature-backed baseline-recovery attempt is being considered because time remains before the submission deadline and substantial reusable infrastructure is available.

This proposal supersedes the earlier blanket recommendation against all further PPO development, but does not authorise unrestricted tuning.

The proposed recovery must:

- Begin with verification of a successful published applied implementation.
- Establish source provenance, licence and exact learning/environment configuration.
- Use development patients and scenarios.
- Define the training budget and competence gate before execution.
- Retain the original main-study artefacts.
- Record all attempted configurations and unsuccessful runs.
- Use a separate experiment identifier and protocol amendment.
- Treat any further experiments involving previously inspected held-out patients as follow-up analyses, not independent untouched confirmation.

No new recovery configuration or training run has yet been approved.

Baseline-recovery results: [PENDING].

The immediate priority remains completion of the original mechanistic analysis and the research paper's methodological foundation.
### EXP-4B — Final interpolation verification and evidence archival (15 December 2026)

The previously outstanding nonmonotonic-rate rejection test was executed using synthetic realised comparator rates of 5%, 15% and 10%, with corresponding outcomes of 30%, 25% and 20%, and a target rate of 12%.

The interpolation function returned `(None, "nonmonotonic_or_duplicate")`, confirming rejection of a nonmonotonic realised-rate relationship.

No experimental outcomes were recalculated, no comparator operating points were changed, and no additional simulator evaluations were performed.

Evidence archival commits:

- `84d671e`: processed experimental results and statistical analyses.
- `244bfdc`: lightweight raw episode results and experimental training records.

Both commits were confirmed in the local Git history and reported remote-tracking branch.

Complete external archive integrity remains [PENDING ARCHIVE VERIFICATION].

The original EXP-4B interpolated estimates remain descriptive comparisons within measured comparator support, rather than exact equal-intervention-budget causal estimates.

(.venv) C:\Users\benjo\Documents\Projects\rl_coursework\bioe70077-glucose-deferral>python -m unittest discover -s tests -p "test_rate_matching.py" -v
test_duplicate_rates_rejected (test_rate_matching.TestRateMatching.test_duplicate_rates_rejected) ... ok
test_exact_operating_point (test_rate_matching.TestRateMatching.test_exact_operating_point) ... ok
test_extrapolation_rejected (test_rate_matching.TestRateMatching.test_extrapolation_rejected) ... ok
test_insufficient_points (test_rate_matching.TestRateMatching.test_insufficient_points) ... ok
test_invalid_outcomes (test_rate_matching.TestRateMatching.test_invalid_outcomes) ... ok
test_invalid_rates (test_rate_matching.TestRateMatching.test_invalid_rates) ... ok
test_linear_interpolation (test_rate_matching.TestRateMatching.test_linear_interpolation) ... ok
test_nonmonotonic_rates_rejected (test_rate_matching.TestRateMatching.test_nonmonotonic_rates_rejected) ... ok

----------------------------------------------------------------------
Ran 8 tests in 0.003s

OK

(.venv) C:\Users\benjo\Documents\Projects\rl_coursework\bioe70077-glucose-deferral>notepad configs\exp_4c_disagreement.json

(.venv) C:\Users\benjo\Documents\Projects\rl_coursework\bioe70077-glucose-deferral>notepad scripts\analyse_disagreement.py

(.venv) C:\Users\benjo\Documents\Projects\rl_coursework\bioe70077-glucose-deferral>python -m unittest discover -s tests -p "test_disagreement_analysis.py" -v
test_all_positive_events (test_disagreement_analysis.TestAveragePrecision.test_all_positive_events) ... ok
test_constant_score_equals_prevalence (test_disagreement_analysis.TestAveragePrecision.test_constant_score_equals_prevalence) ... ok     
test_empty_input (test_disagreement_analysis.TestAveragePrecision.test_empty_input) ... ok
test_invalid_labels (test_disagreement_analysis.TestAveragePrecision.test_invalid_labels) ... ok
test_invalid_scores (test_disagreement_analysis.TestAveragePrecision.test_invalid_scores) ... ok
test_known_example (test_disagreement_analysis.TestAveragePrecision.test_known_example) ... ok
test_no_positive_events (test_disagreement_analysis.TestAveragePrecision.test_no_positive_events) ... ok
test_perfect_ranking (test_disagreement_analysis.TestAveragePrecision.test_perfect_ranking) ... ok
test_reversed_ranking (test_disagreement_analysis.TestAveragePrecision.test_reversed_ranking) ... ok
test_tie_order_invariance (test_disagreement_analysis.TestAveragePrecision.test_tie_order_invariance) ... ok
test_current_row_is_first_future_outcome (test_disagreement_analysis.TestPredictionWindows.test_current_row_is_first_future_outcome) ...ok
test_episode_boundaries (test_disagreement_analysis.TestPredictionWindows.test_episode_boundaries) ... ok
test_full_episode_window_count (test_disagreement_analysis.TestPredictionWindows.test_full_episode_window_count) ... ok
test_future_window_alignment (test_disagreement_analysis.TestPredictionWindows.test_future_window_alignment) ... ok
test_incident_eligibility (test_disagreement_analysis.TestPredictionWindows.test_incident_eligibility) ... ok
test_incomplete_episode (test_disagreement_analysis.TestPredictionWindows.test_incomplete_episode) ... ok
test_initial_low_glucose (test_disagreement_analysis.TestPredictionWindows.test_initial_low_glucose) ... ok
test_invalid_bg (test_disagreement_analysis.TestPredictionWindows.test_invalid_bg) ... ok
test_strict_event_threshold (test_disagreement_analysis.TestPredictionWindows.test_strict_event_threshold) ... ok
test_all_state_and_incident_accounting (test_disagreement_analysis.TestWindowAccounting.test_all_state_and_incident_accounting) ... ok   

----------------------------------------------------------------------
Ran 20 tests in 0.125s

OK

(.venv) C:\Users\benjo\Documents\Projects\rl_coursework\bioe70077-glucose-deferral>git add configs\exp_4c_disagreement.json scripts\analyse_disagreement.py tests\test_disagreement_analysis.py

(.venv) C:\Users\benjo\Documents\Projects\rl_coursework\bioe70077-glucose-deferral>git commit -m "Implement frozen disagreement informativeness analysis"
[main d6e4847] Implement frozen disagreement informativeness analysis
 3 files changed, 1127 insertions(+)
 create mode 100644 configs/exp_4c_disagreement.json
 create mode 100644 scripts/analyse_disagreement.py
 create mode 100644 tests/test_disagreement_analysis.py

(.venv) C:\Users\benjo\Documents\Projects\rl_coursework\bioe70077-glucose-deferral>git push origin main
Enumerating objects: 12, done.
Counting objects: 100% (12/12), done.
Delta compression using up to 20 threads
Compressing objects: 100% (8/8), done.
Writing objects: 100% (8/8), 7.20 KiB | 1.03 MiB/s, done.
Total 8 (delta 4), reused 0 (delta 0), pack-reused 0 (from 0)
remote: Resolving deltas: 100% (4/4), completed with 4 local objects.
To https://github.com/BenTJones/bioe70077-glucose-deferral.git
   244bfdc..d6e4847  main -> main

(.venv) C:\Users\benjo\Documents\Projects\rl_coursework\bioe70077-glucose-deferral>git add scripts\test_rate_matching.py
fatal: pathspec 'scripts\test_rate_matching.py' did not match any files

(.venv) C:\Users\benjo\Documents\Projects\rl_coursework\bioe70077-glucose-deferral>git add tests\test_rate_matching.py  

(.venv) C:\Users\benjo\Documents\Projects\rl_coursework\bioe70077-glucose-deferral>git commit -m "Rate matching regression verification"
[main 53cdd75] Rate matching regression verification
 1 file changed, 85 insertions(+)
 create mode 100644 tests/test_rate_matching.py

(.venv) C:\Users\benjo\Documents\Projects\rl_coursework\bioe70077-glucose-deferral>git push origin main
Enumerating objects: 6, done.
Counting objects: 100% (6/6), done.
Delta compression using up to 20 threads
Compressing objects: 100% (4/4), done.
Writing objects: 100% (4/4), 872 bytes | 872.00 KiB/s, done.
Total 4 (delta 2), reused 0 (delta 0), pack-reused 0 (from 0)
remote: Resolving deltas: 100% (2/2), completed with 2 local objects.
To https://github.com/BenTJones/bioe70077-glucose-deferral.git
   d6e4847..53cdd75  main -> main

(.venv) C:\Users\benjo\Documents\Projects\rl_coursework\bioe70077-glucose-deferral>python -m scripts.analyse_disagreement --config configs\exp_4c_disagreement.json
Analysing: E01_B
Analysing: E02_B
Analysing: E03_B
Analysing: E04_B
Analysing: E05_B

COVERAGE
            decisions  complete_windows  incomplete_windows  incident_complete_windows  incident_incomplete_windows
cohort
adolescent     195879            191379                4500                     127308                         1083
adult           47828             46928                 900                      35173                          567
child           73966             69466                4500                      29234                           38

ENSEMBLE SUMMARY
ensemble_id     cohort   analysis  complete_windows  event_prevalence  ap_disagreement  ap_observable_risk  ap_difference
        E01 adolescent all_states             34968            0.4524           0.9082              0.9757        -0.0675
        E01 adolescent   incident             21268            0.1065           0.1719              0.5107        -0.3388
        E01      adult all_states              9248            0.4575           0.9642              0.9802        -0.0160
        E01      adult   incident              5414            0.0789           0.3095              0.4705        -0.1611
        E01      child all_states             10498            0.6957           0.9507              0.9951        -0.0444
        E01      child   incident              4321            0.2638           0.2358              0.8024        -0.5666
        E02 adolescent all_states             39252            0.3840           0.6002              0.9625        -0.3622
        E02 adolescent   incident             26535            0.0955           0.2722              0.4796        -0.2075
        E02      adult all_states              9420            0.2506           0.2660              0.8822        -0.6162
        E02      adult   incident              7456            0.0581           0.0505              0.3162        -0.2657
        E02      child all_states             14886            0.6654           0.8942              0.9871        -0.0929
        E02      child   incident              6412            0.2308           0.6455              0.5889         0.0566
        E03 adolescent all_states             42664            0.3338           0.6212              0.9421        -0.3209
        E03 adolescent   incident             30663            0.0787           0.2982              0.3125        -0.0143
        E03      adult all_states              9420            0.0577           0.2146              0.5770        -0.3624
        E03      adult   incident              8989            0.0139           0.0774              0.0978        -0.0204
        E03      child all_states             17368            0.6688           0.8301              0.9884        -0.1583
        E03      child   incident              7298            0.2203           0.5703              0.5902        -0.0199
        E04 adolescent all_states             38040            0.3973           0.2554              0.9637        -0.7082
        E04 adolescent   incident             25254            0.0990           0.0589              0.4719        -0.4130
        E04      adult all_states              9420            0.3036           0.2232              0.9091        -0.6859
        E04      adult   incident              7035            0.0735           0.0551              0.3975        -0.3423
        E04      child all_states             13687            0.6740           0.4764              0.9865        -0.5101
        E04      child   incident              5806            0.2382           0.1395              0.5549        -0.4154
        E05 adolescent all_states             36455            0.4156           0.8387              0.9666        -0.1280
        E05 adolescent   incident             23588            0.1038           0.1403              0.4775        -0.3372
        E05      adult all_states              9420            0.3842           0.9042              0.9539        -0.0497
        E05      adult   incident              6279            0.0825           0.2509              0.4577        -0.2068
        E05      child all_states             13027            0.6869           0.9149              0.9885        -0.0737
        E05      child   incident              5397            0.2505           0.1899              0.6080        -0.4181

COHORT SUMMARY
    cohort   analysis  total_ensembles  valid_ensembles  complete_windows  excluded_incomplete_windows  mean_event_prevalence  mean_ap_disagreement  mean_ap_observable_risk  mean_ap_difference  sd_ap_difference
adolescent all_states                5                5            191379                         4500                 0.3966            
    0.6447                   0.9621             -0.3174            0.2515
adolescent   incident                5                5            127308                         1083                 0.0967            
    0.1883                   0.4505             -0.2622            0.1571
     adult all_states                5                5             46928                          900                 0.2907            
    0.5144                   0.8605             -0.3460            0.3104
     adult   incident                5                5             35173                          567                 0.0614            
    0.1487                   0.3480             -0.1993            0.1208
     child all_states                5                5             69466                         4500                 0.6781            
    0.8133                   0.9891             -0.1759            0.1914
     child   incident                5                5             29234                           38                 0.2407            
    0.3562                   0.6289             -0.2727            0.2740

SCORE SUMMARY
ensemble_id     cohort  decisions  disagreement_mean  disagreement_sd  disagreement_p05  disagreement_median  disagreement_p95  any_member_saturation_pct  member_saturation_pct
        E01 adolescent      35868            0.21899          0.07125           0.13694              0.19036           0.33126           
             0.0                    0.0
        E01      adult       9428            0.22613          0.07452           0.13816              0.21142           0.33126           
             0.0                    0.0
        E01      child      11398            0.24337          0.07801           0.13744              0.25414           0.33126           
             0.0                    0.0
        E02 adolescent      40152            0.09610          0.02376           0.05593              0.09942           0.12530           
             0.0                    0.0
        E02      adult       9600            0.09484          0.01557           0.06771              0.09508           0.11934           
             0.0                    0.0
        E02      child      15786            0.10852          0.02062           0.06807              0.11622           0.12839           
             0.0                    0.0
        E03 adolescent      43564            0.18827          0.03110           0.13626              0.18938           0.23433           
             0.0                    0.0
        E03      adult       9600            0.18066          0.03133           0.12609              0.18233           0.22541           
             0.0                    0.0
        E03      child      18268            0.19311          0.02817           0.15896              0.18848           0.24345           
             0.0                    0.0
        E04 adolescent      38940            0.18470          0.03327           0.12717              0.17695           0.24467           
             0.0                    0.0
        E04      adult       9600            0.18269          0.02163           0.15735              0.17719           0.22193           
             0.0                    0.0
        E04      child      14587            0.16803          0.03664           0.12697              0.16603           0.25069           
             0.0                    0.0
        E05 adolescent      37355            0.20337          0.07756           0.06502              0.20582           0.29262           
             0.0                    0.0
        E05      adult       9600            0.19624          0.08037           0.06390              0.20772           0.29171           
             0.0                    0.0
        E05      child      13927            0.23263          0.07817           0.06191              0.28268           0.29454           
             0.0                    0.0

Runtime: 13.19374900002731
Saved: results\processed\EXP-4\disagreement\20261215T205651516660Z


### EXP-4D — Stage 1: Episode-level failure mechanisms (15 December 2026)

**Status:** Episode-level analysis complete.

**Objective:** Characterise physiological termination direction, timing, insulin exposure, patient heterogeneity and representative paired C/F episodes using the frozen primary experimental conditions.

**Implementation and provenance**

- Configuration: `configs/exp_4d_failure.json`.
- Analysis: `scripts/analyse_failure_mechanisms.py`.
- Tests: `tests/test_failure_mechanisms.py`.
- Implementation commit: `57bdffe`, push confirmed.
- Regression tests: 12/12 passed in 0.049 seconds.
- Run ID: `20261215T211334335620Z`.
- Output: `results/processed/EXP-4/failure_mechanisms/20261215T211334335620Z/`.
- Analysis runtime: 2.610933 seconds.

Direct inspection of installed `T1DSimEnv.step()` reconfirmed the inherited physiological termination condition: interval-averaged BG below 10 or above 600 mg/dL, using strict inequalities.

**Data coverage**

All 5720 primary-condition episodes were included, comprising 1100 episodes each for A, B, C, F and G, and 220 standalone reference episodes.

All 3145 physiological terminations were lower-bound failures. No upper-bound or unclassified terminations occurred.

| Controller | Lower-bound failures | Nonterminated episodes |
|---|---:|---:|
| A | 694 | 406 |
| B | 610 | 490 |
| C | 610 | 490 |
| D | 2 | 218 |
| F | 587 | 513 |
| G | 642 | 458 |

**Ungated ensemble and reference comparison**

| Cohort | B mean applied rate (U/min) | D mean applied rate (U/min) | B termination (%) | B completion (%) |
|---|---:|---:|---:|---:|
| Adult | 0.0437 | 0.0335 | 1.0 | 99.6417 |
| Adolescent | 0.0440 | 0.0273 | 30.0 | 81.6162 |
| Child | 0.0428 | 0.0152 | 91.8 | 30.8192 |

The ungated ensemble exhibited similar mean applied rates across the three cohorts, whereas the privileged reference exhibited substantially lower mean rates in younger virtual populations.

This is consistent with inadequate learned adaptation to physiological heterogeneity. It does not establish a causal dosing mechanism or prove that learned actions are constant. Differences in information access, action authority and observed episode duration confound comparisons with the reference.

Eight of ten virtual children experienced physiological termination in all 50 ungated episodes per patient. Adolescent#003 also terminated in all 50 ungated episodes. Failure therefore persisted across independent ensembles and scenarios for particular virtual patients.

**Representative trajectory selection**

Nine paired C/F cases were selected using the frozen minimum, maximum and median-nearest observed TBR70 difference rule, with deterministic tie resolution.

| Cohort | Case | Ensemble | Patient | Scenario | C−F TBR70 (pp) |
|---|---|---|---|---|---:|
| Adult | Minimum | E04 | adult#008 | 300005 | -21.8750 |
| Adult | Median | E02 | adult#003 | 300009 | +3.1250 |
| Adult | Maximum | E05 | adult#008 | 300008 | +31.6667 |
| Adolescent | Minimum | E01 | adolescent#001 | 300003 | -23.9583 |
| Adolescent | Median | E01 | adolescent#009 | 300009 | +1.4572 |
| Adolescent | Maximum | E05 | adolescent#001 | 300005 | +32.9167 |
| Child | Minimum | E03 | child#007 | 300006 | -24.6091 |
| Child | Median | E01 | child#005 | 300003 | +0.0890 |
| Child | Maximum | E02 | child#007 | 300008 | +26.5917 |

Extreme child cases exhibited unequal episode completion between C and F. The child median case terminated under both controllers and exhibited a realised C−F deferral difference of +32.5121 percentage points.

Representative cases are illustrative and must not be interpreted independently of intervention-rate mismatch or termination-related outcome censoring.

**Interpretation and next steps**

The dominant terminal failure mode is simulated hypoglycaemia. Combined with EXP-4C's absence of deterministic exact-boundary action saturation and EXP-5B's unsuccessful action-range expansion, the evidence motivates investigation of action parameterisation, temporal responsiveness and patient-specific feasibility rather than further arbitrary expansion of action authority.

Time-resolved action behaviour, disagreement preceding failure and representative trajectory extraction remain pending under EXP-4D stage 2.

No additional simulation, policy training, gate calibration or checkpoint selection was performed. Original frozen experimental outcomes remain unchanged. All findings are restricted to virtual-patient simulation.

### EXP-4D — Stage 2: Temporal policy failure diagnostics (15 December 2026)

**Status:** Complete.

**Objective:** Characterise temporal action variability, observable-glucose-dependent policy behaviour and pretermination dynamics, and extract the nine previously selected paired C/F representative cases.

**Implementation and provenance**

- Configuration: `configs/exp_4d_temporal.json`.
- Analysis: `scripts/analyse_failure_trajectories.py`.
- Tests: `tests/test_failure_trajectories.py`.
- Implementation commit: `a696b1d`, push confirmed.
- Regression tests: 10/10 passed in 0.005 seconds.
- Run ID: `20261215T212631943622Z`.
- Output: `results/processed/EXP-4/failure_trajectories/20261215T212631943622Z/`.
- Runtime: 16.050712 seconds.

**Coverage**

The analysis included all five accepted ungated ensemble jobs, comprising 1100 episodes and 317673 decisions.

All 610 terminated ungated episodes contained sufficient observations for two consecutive 30-minute pretermination windows. No short terminated episodes were excluded.

All 18 representative C/F trajectories corresponding to the nine previously selected cases were extracted.

**Action responsiveness**

Mean within-episode coefficients of variation, averaged across ensembles, were approximately 8.76%, 11.57% and 13.72% for adults, adolescents and children, respectively.

E01 exhibited the lowest action variability across all cohorts, while E03 exhibited the highest.

All 15 ensemble–cohort groups exhibited positive mean within-episode high-minus-low observable-CGM action contrasts. However, only 22 adult, 271 adolescent and 65 child episodes contained both glucose categories.

The ensemble policies therefore exhibited observable-glucose-dependent behaviour rather than universally constant actions. The magnitude of this responsiveness varied substantially between ensembles.

**Pretermination dynamics**

Across the 11 ensemble–cohort groups containing physiological terminations, the absolute change in mean applied insulin rate between the consecutive 30-minute pretermination windows did not exceed approximately 0.000237 U/min, based on the rounded reported output.

Disagreement changes varied in direction between ensembles. There was no consistent increase in disagreement immediately before physiological failure.

Mean observable-CGM changes between the windows were small. Sensor measurement clipping is a candidate explanation requiring verification against the installed sensor parameters and recorded trajectories.

**Interpretation**

The temporal findings are consistent with insufficient adaptation of learned actions during deteriorating physiological states. They do not establish an isolated causal failure mechanism.

The results motivate investigation of action representation, policy initialisation, partial observability and temporal credit assignment using documented published PPO implementations.

**Limitations**

State-action associations are descriptive and conditional on observed closed-loop trajectories. Episodes without both low and high CGM observations do not contribute to the paired state-action contrast.

Pretermination analyses are retrospectively aligned to observed failure times and do not establish prospective predictive capability.

Small mean changes may conceal heterogeneous individual episode responses. No optimal action is available to directly quantify correlated policy errors.

These temporal diagnostics are exploratory extensions, while representative-case extraction follows the frozen evaluation protocol.

No additional simulation, policy training, checkpoint selection or gate calibration was performed. The original main-study results remain unchanged.

EXP-4B, EXP-4C and both EXP-4D regression suites have cumulatively passed all 50 tests. Full-precision results are retained in the saved CSV files.

**Next:** Audit the published RL4T1D PPO implementation before defining a bounded baseline-recovery protocol.

### EXP-7A — Literature-informed LSTM architecture development (15 December 2026)

**Status:** Component implementation verified; PPO optimisation integration test pending.

RL4T1D was inspected at upstream revision `ea9e1723b1d0961474887af3de2f683c941881bd` under its MIT licence.

Inspection of `agents/models/feature_extracter.py`, `actor_critic.py`, `policy.py` and `agents/algorithm/ppo.py` confirmed that the upstream PPO formulation uses fixed-history LSTM feature extraction rather than recurrent hidden states retained across environment decisions.

Separate actor and critic LSTM encoders are used upstream. Its policy also differs from standard SB3 PPO through state-dependent Gaussian standard deviation, bounded mean outputs, dense network architecture and optimisation settings.

The recovery implementation retains SB3 PPO and the existing SimGlucose environment. A new fixed-history feature extractor was implemented in `src/agents/history_lstm.py`, transforming the existing 61-dimensional observation into a chronological 21 × 3 representation.

The candidate architecture uses a single unidirectional LSTM layer with 16 hidden units. Separate actor and critic encoders and the original dense network widths are proposed for integration.

All seven initial component tests passed in 3.032 seconds, covering temporal alignment, reset-padding representation, output dimensions, batch independence, gradient propagation and checkpoint compatibility.

Implementation commit `334595e` was pushed successfully.

This is a literature-informed architectural adaptation, not an exact reproduction of RL4T1D. No physiological simulation training or competence assessment has yet been performed.

The original experimental study remains frozen. Nonlinear action representation, policy initialisation, reward formulation and temporal credit assignment will be investigated separately before recovery training begins.

### EXP-7A — PPO optimiser integration verification

All eight LSTM regression and integration tests passed in 2.320 seconds.

The synthetic PPO optimisation test confirmed successful parameter updates in both independently instantiated LSTM encoders:

- Actor maximum absolute parameter change: 0.00093109.
- Critic maximum absolute parameter change: 0.00241790.

Optimiser integration test committed and pushed under `303ae7d`.

These results establish technical compatibility between the custom fixed-history LSTM feature extractor and the existing SB3 PPO implementation. They do not establish physiological control competence.

Inspection of RL4T1D's reward normaliser established that its average mode centres rewards by subtracting a running reward mean, without variance scaling. Its complete advantage-estimation formulation remains under investigation.

The initial recovery comparison will retain the existing reward formulation to avoid confounding architectural changes with altered learning objectives.

Original experimental configurations, checkpoints and results remain unchanged.

### EXP-7A — Glucose environment and PPO architecture integration (16 December 2026)

Configuration-driven selection of the fixed-history LSTM architecture was integrated into the existing SB3 PPO trainer. The original MLP remains the default architecture.

An optional single-training-patient restriction was added to the development environment, subject to existing patient and scenario partition safeguards.

All eight recovery integration tests passed in 2.512 seconds. All eight LSTM component and optimisation tests subsequently passed in 1.660 seconds.

The complete regression suite passed all 251 tests in 33.625 seconds.

Integration commit `d7f9709` was pushed successfully.

RL4T1D remains a methodological reference at revision `ea9e1723b1d0961474887af3de2f683c941881bd`. Its PPO implementation is not currently an execution dependency. The recovery controller uses inherited SB3 PPO, SimGlucose and a custom fixed-history LSTM feature extractor informed by the published architecture.

No recovery glucose-policy training or competence assessment has yet been completed.

Next: implement an evaluation-only adapter separating scenario generalisation from patient generalisation, followed by a matched single-patient MLP versus LSTM feasibility experiment.

The original study, checkpoints, evaluation results and primary deferral hypothesis remain unchanged. Recovery experiments are exploratory follow-up work undertaken after inspection of the original results.

### EXP-7A — Development evaluation adapter (16 December 2026)

An evaluation-only environment adapter was implemented to evaluate the predesignated training patient using validation scenarios while retaining the existing simulator dynamics and scenario-partition safeguards.

All eight adapter tests passed in 0.062 seconds. The full regression suite passed 259 tests in 21.082 seconds.

Implementation commit `b711f04` was pushed successfully.

The adapter supports explicit patient and scenario selection, rejects held-out patients and forbidden scenario seeds, and disables the ordinary Gymnasium training interface.

### EXP-7B — Matched architectural feasibility experiment

**Objective:** Determine whether the fixed-history LSTM architecture improves single-patient PPO learning relative to the original MLP under matched training conditions.

The original SB3 implementation, simulator dynamics, affine action representation, observation information and terminal-corrected reward remain unchanged.

Both candidates train on adult#001 with seed 7101 for 102400 transitions. Final checkpoints are designated in advance for evaluation.

Evaluation separates scenario generalisation on adult#001 from patient generalisation on adult#004 and adult#005. Each patient is evaluated using validation scenario seeds 200000–200009.

The original validation scenarios have previously been used in development. This is exploratory recovery work, not an untouched confirmatory experiment.

The primary feasibility criteria are mean observed-time TIR of at least 70%, mean TBR70 no greater than 10%, zero physiological terminations, full episode completion, and higher mean TIR than both the initial policy and random comparator.

These criteria are simulator-specific research criteria, not evidence of clinical safety.

Configuration: `configs/exp_7b_feasibility.json`.

Matched training configurations: `configs/exp_7b_r0.json` and `configs/exp_7b_r1.json`.

Initial exploration diagnostics and paired evaluation are implemented separately.

RL4T1D is a methodological reference, not a directly inherited PPO execution dependency. The original coursework contribution remains uncertainty-guided policy deferral.

**Results:** [PENDING RUN: EXP-7B]

### EXP-7B — Prospective training-budget amendment (16 December 2026)

The initial feasibility experiment specified 102400 transitions per candidate. Before recovery training commenced, the budget was increased to 251904 transitions per candidate, corresponding to 123 complete PPO rollouts of 2048 transitions.

This matches the actual per-policy training budget of the original EXP-1 experiment and reduces the risk of prematurely rejecting the LSTM architecture because of insufficient training.

Both architectures receive identical environmental interaction and nominal optimisation budgets. The patient, training seed, observation representation, reward, action mapping, PPO hyperparameters, evaluation scenarios, competence criteria and final-checkpoint selection rule remain unchanged.

The initial configuration was preserved in commit `55f0a0e`.

All six feasibility tests passed in 0.019 seconds before the budget amendment.

Initial policy diagnostics were recorded in `results/processed/EXP-7B/preflight/20261216T140334762475Z`.

Both architectures exhibited an initial normalised Gaussian standard deviation of 0.367879 and approximately 0.656% combined action-boundary probability on the three inspected initial observations.

The MLP contained 16387 trainable policy parameters, while the LSTM-based policy contained 13315, representing approximately 18.75% fewer parameters.

No recovery training outcomes informed this amendment. The original experimental study remains frozen.

Recovery training results: [PENDING RUN: EXP-7B].

### EXP-7B — Matched single-patient architectural feasibility results (16 December 2026)

Both the MLP (R0) and fixed-history LSTM (R1) PPO policies completed 251904 training transitions using adult#001 and training seed 7101.

Training run identifiers:

- R0: `20261216T141627682054Z`
- R1: `20261216T141634479982Z`

Training runtimes were 5165.425 and 5312.474 seconds, respectively. The run timestamps indicate overlapping execution; throughput is therefore not an isolated architectural runtime comparison.

The paired evaluation comprised 180 episodes and 86400 realised simulator decisions. All episodes completed the full 1440-minute horizon without physiological termination.

Both candidates passed the prespecified single-patient feasibility criteria.

On adult#001, R0 achieved 98.333% TIR and 1.125% TBR70, while R1 achieved 96.500% TIR and 0.333% TBR70.

Across the two validation patients, R0 achieved 53.219% mean TIR and 35.969% mean TBR70. R1 achieved 71.573% mean TIR and 18.604% mean TBR70.

On adult#004, the LSTM improved TIR by 29.208 percentage points and reduced TBR70 by 34.729 percentage points. The direction of improvement was consistent across all ten paired scenarios. Mean applied insulin delivery was approximately 42% lower than for the MLP.

Neither architecture satisfied the original population-level competence requirements. The LSTM represents a promising recovery candidate, rather than an established competent population controller.

The results remain exploratory because only one independent training seed per architecture was evaluated and the validation scenarios were previously used in development.

The apparent advantage may reflect temporal representation learning, altered mean insulin exposure, or both. A constant-action comparator and temporal responsiveness analysis are proposed before further architectural changes.

The original study remains frozen. No clinical conclusions or claims of reproduced RL4T1D performance are made.

Full trajectory integrity and training provenance audit: [PENDING].

### EXP-7B — Full trajectory and optimisation audit (16 December 2026)

The complete evaluation archive from `results/raw/EXP-7B/evaluation/20261216T160556002168Z` was inspected.

All eight recorded output SHA-256 hashes matched. The archive contained 180 unique episodes and 86400 unique decision records, with 480 decisions per episode. All episodes reached the full horizon without physiological termination.

TIR, TBR70 and mean applied insulin were independently recalculated from the decision-level trajectories and agreed with the episode metrics. Paired initial glucose, component seeds and meal disturbances matched.

Both training runs and evaluation recorded Git revision `4eda248e33abe966d7ffbe5955f046e52832c65c`.

Both progress files contained 123 PPO rollout summaries. The mean logged episode reward across the final 20 rollouts was -13.5970 for R0 and -10.9215 for R1.

Mean within-episode Pearson correlations between pre-action CGM and applied insulin for R0 were -0.7783, -0.9098 and -0.6265 for adult#001, adult#004 and adult#005, respectively. Corresponding R1 correlations were +0.9817, +0.9920 and +0.9855.

The correlation was negative in all 30 R0 final-policy episodes and positive in all 30 R1 final-policy episodes.

Mean within-episode insulin-rate coefficients of variation were 5.94%, 10.58% and 4.06% for R0, and 16.36%, 39.40% and 17.83% for R1.

These exploratory findings indicate a different observation-dependent action strategy in the LSTM candidate. Closed-loop associations do not establish causal policy responsiveness or isolate the contribution of temporal memory.

Both models remain insufficiently competent across the two validation patients. Independent-seed multi-patient training is proposed before further action-space or reward modifications.

Bulk raw trajectory files are to be excluded from ordinary Git tracking but retained in verified external archives and the required supplementary research materials.

Local regeneration of the new trajectory statistics: [PENDING].

### EXP-7D — Population-level architectural recovery

Following the single-patient feasibility findings from EXP-7B, the MLP and fixed-history LSTM architectures will be compared under the original six-adult training distribution.

The experiment uses five matched training-seed pairs (7201–7205), with 251904 transitions per policy and a total budget of 2519040 transitions.

The observation representation, affine action mapping, terminal-corrected reward and PPO hyperparameters remain unchanged. The single-training-patient restriction is removed. The final checkpoint is designated in advance.

Evaluation uses adult#004 and adult#005 with validation scenario seeds 200000–200009. These scenarios constitute reused development data.

Population competence requires pooled mean TBR70 no greater than 10%, each patient's mean TBR70 no greater than 20%, pooled mean TIR of at least 70%, no physiological terminations, full completion, and improved pooled TIR relative to initial and random policies.

Competence will be reported separately for every independent training seed. Consistent individual-policy competence requires all five seeds to pass. No policies will be excluded on the basis of performance.

The complete five-member ensemble may additionally be assessed on validation data without excluding unsuccessful members.

This is an exploratory follow-up to the original frozen study. No original held-out outcomes will be used to select recovery hyperparameters or checkpoints.

Configuration: `configs/exp_7d_population.json`.

Results: [PENDING RUN: EXP-7D].

### EXP-7D — Population-level architectural comparison (17 December 2026)

All ten PPO policies completed their prescribed 251904 training transitions, giving a combined training budget of 2519040 transitions across five matched training-seed pairs.

Training commit: `0906c351aaa0908ee35b2934cdcab97fd64fe69a`.

Evaluation runner implementation commit: `4649750`.

The evaluation comprised 800 episodes and 384000 simulator decisions. All episodes reached 100% completion.

Preliminary aggregation of the rounded terminal metrics indicated mean validation TIR of approximately 64.86% for MLP and 60.92% for LSTM, with corresponding mean TBR70 of 28.94% and 33.94%.

The LSTM produced lower pooled TIR in all five matched seed comparisons and lower pooled TBR70 in only one of five comparisons.

Neither architecture satisfied the prespecified population competence requirements. None of the five trained LSTM policies improved pooled TIR over the random comparator.

The favourable single-patient LSTM results from EXP-7B therefore did not generalise to the population-training experiment.

The findings motivate further investigation of policy responsiveness, patient-specific training exposure, temporal credit assignment and observation-feature scaling.

A configuration-only GAE lambda modification from 0.95 to 0.97 is proposed, subject to review of the complete training diagnostics.

The original study and all completed recovery runs remain preserved. No unsuccessful seeds will be excluded.

Exact CSV-based aggregation and learning-mechanism audit: [PENDING].

### EXP-7D — Complete training and action-responsiveness audit (17 December 2026)

The population summary and diagnostic archives were inspected. All five processed-output SHA-256 hashes and all 40 recorded raw-evidence hashes matched.

All ten progress files contained 123 PPO rollout summaries. Evaluation trajectories contained 384000 decisions across 800 unique episodes, with complete episode horizons. TIR, TBR70 and mean applied insulin were independently recalculated and agreed with the recorded episode metrics.

The monitor logs contained 2622 MLP and 2629 LSTM completed or terminated training episodes. Eight MLP and 32 LSTM episodes ended before the full horizon.

All recorded training patients and scenario seeds belonged to the intended training partitions. Patient-level transition exposure was reasonably balanced, ranging from approximately 15.7% to 17.9% across the six adults.

Mean logged episode rewards across the first and final 20 rollout summaries were -33.7882 and -32.5707 for the MLP, and -35.2128 and -38.4945 for the LSTM.

The population-trained LSTM exhibited substantially reduced action variability compared with the single-patient feasibility policy. Mean within-episode applied-action CV on adult#004 was 1.5063% for LSTM and 17.7238% for MLP. On adult#005, corresponding values were 1.1973% and 8.4368%.

All five population-trained LSTM policies exhibited low action variability on adult#004, with seed-level means between approximately 0.68% and 2.50%.

No exact learned-action-boundary saturation was observed in the 48000 final-LSTM evaluation decisions.

The results indicate weak action modulation and inadequate population-level learning. Balanced patient exposure makes gross sampling imbalance an unlikely explanation, although representational limitations and conflicting patient-specific learning objectives remain possible.

The diagnostic statistics were calculated from the supplied experimental archives with AI assistance. Local regeneration through a version-controlled analysis script remains pending. The original checkpoint binaries were not independently rehashed during this archive audit.

### EXP-7E — Training execution (17 December 2026)

All three fixed-history LSTM PPO candidates using GAE lambda 0.97 completed their prescribed 251904 training transitions.

Training run identifiers:

- Seed 7201: `20261217T134436986257Z`
- Seed 7202: `20261217T134440907299Z`
- Seed 7203: `20261217T134452752823Z`

Training runtimes were 11096.543, 11203.646 and 11128.184 seconds, respectively.

The total additional interaction budget was 755712 transitions, with approximately 9.29 aggregate worker-hours of training.

The corresponding EXP-7D lambda-0.95 control policies are retained without modification.

Their mean pooled validation TIR across the three matched seeds was 61.938%, with mean TBR70 of 32.833%.

Successful execution does not establish physiological competence or improved learning.

Candidate validation results: [PENDING RUN: EXP-7E EVALUATION].

Matched configuration, checkpoint and runtime-environment audit: [PENDING].

All conclusions remain specific to the research simulator.

### EXP-7E — GAE recovery outcome (17 December 2026)

All three lambda-0.97 candidates completed their prescribed training and validation evaluations. Both uploaded analysis archives passed ZIP integrity checks, and all seven recorded processed-output SHA-256 hashes matched.

Relative to the matched lambda-0.95 controls, mean pooled TBR70 decreased by 4.354 percentage points and mean TBR54 decreased by 4.913 percentage points. Mean TIR decreased by 0.024 percentage points, while mean TAR180 increased by 4.378 percentage points.

All three seeds reduced pooled TBR70 without additional evaluation terminations. However, the mean TIR improvement requirement was not satisfied. No candidate met the population competence criteria.

The prespecified advancement decision is therefore negative.

Seed 7203 exhibited the largest reduction in hypoglycaemia and increased action variability, whereas seeds 7201 and 7202 exhibited reduced action variability. The beneficial response was not consistently replicated.

The complete comparison is preserved in `results/processed/EXP-7E/gae_comparison/20261217T224732057099Z`.

The next proposed recovery intervention is a literature-informed nonlinear action representation, motivated by the constrained physical action range and inefficient exploration of the affine representation.

GAE lambda will revert to 0.95. Insulin-history scaling, reward formulation and LSTM architecture will remain unchanged.

The action-mapping and action-ceiling effects will be investigated separately. Simulator action units, native pump limits, initial exploration distributions and nonlinear ensemble aggregation must be audited before training.

EXP-7F implementation and results: [PENDING].

### EXP-7F — Action representation and simulator interface audit

The proposed zero-preserving exponential transformation was implemented in `src/envs/action_transform.py`. All eight mathematical tests passed.

Inspection of the installed SimGlucose Insulet pump confirmed minimum basal and bolus rates of zero, maximum basal and bolus rates of 30 U/min, and an effective quantisation increment of approximately 8.3333e-6 U/min for both channels.

Requested basal rates of 0, 0.1 and 0.3 U/min were applied without clipping. A zero bolus request produced zero bolus delivery.

The simulator combines separately quantised basal and bolus rates into one insulin input at each internal minute. These properties apply to the installed research simulator and do not establish clinical dosing equivalence or safety.

A factorial recovery experiment is proposed using affine and exponential mappings at original and expanded experimental action ceilings of 0.1 and 0.3 U/min.

Exponential curvature is fixed at 4.0. The LSTM architecture, reward, history representation and PPO parameters remain unchanged except for deterministic initialisation calibration. GAE lambda returns to 0.95.

Three matched training seeds, 7201–7203, are retained. Existing EXP-7D LSTM policies constitute the F0 controls. Nine additional policies are planned, with a combined training budget of 2267136 transitions.

Initialisation calibration matches the original nominal physical-action median and approximate local exploration scale, but does not imply equality of complete physical exploration distributions.

Affine backward compatibility, simulator integration, configuration equivalence and actual actor exploration distributions must be verified before training.

Nonlinear ensemble aggregation remains outside this implementation stage.

Integration tests: [PENDING].

Initialisation preflight: [PENDING].

Training and validation outcomes: [PENDING RUN: EXP-7F].

### EXP-7F — Exponential mapping integration and factorial preparation

The optional exponential action mapping was integrated into the existing environment wrapper while retaining the original affine arithmetic as the default.

All eight mathematical transformation tests, 18 original action-mapping tests, nine exponential integration tests and four configuration-generator tests passed.

The complete 306-test regression suite passed in 30.120 seconds.

Nine candidate training configurations were generated with a combined interaction budget of 2267136 transitions. Configuration comparisons confirmed the intended representation, ceiling, initialisation and experiment-identifier differences.

The preflight will examine the actual saved F0 initial checkpoints and newly constructed F1–F3 initial policies using matched observations from all six training patients, training scenario seeds 100000–100002, and observation-history steps 0, 10 and 20.

Initial physical-action distributions will be approximated using 1024 deterministic Gaussian quantile nodes and the installed simulator pump.

The proposed initialisation-comparability criteria are an absolute median difference no greater than 0.0025 U/min, physical exploration SD ratio between 0.75 and 1.25, boundary probability no greater than 0.05, and identical policy parameter counts and diagnostic observations.

These are engineering comparability criteria, not clinical safety thresholds.

Candidate advancement requires all three predetermined seeds to pass population competence. Learning improvement will be assessed against each policy's initial checkpoint and the common F0 random comparator, with condition-specific random comparisons also retained.

If multiple conditions qualify, lower mean validation TBR70 takes precedence, followed by higher mean TIR.

The original held-out results remain frozen. EXP-7F is an exploratory development experiment.

Initialisation preflight outcome: [PENDING].

Final implementation revision: [PENDING].

Training and evaluation results: [PENDING RUN: EXP-7F].
### EXP-7F — Initialisation preflight and training launch

All 311 regression tests passed in 31.104 seconds.

Implementation commit: `446c270`.

Preflight run: `20261217T234320078182Z`.

All 648 conditional action distributions were evaluated using training-only diagnostic observations.

All prespecified initialisation checks passed, including matched median physical actions, comparable physical exploration scales, identical parameter counts and bounded normalised-action clipping probabilities.

F3 retained a comparable initial physical-action distribution while expanding the available simulator action range.

Training will use two concurrent CPU workers, selected on the basis of previously observed aggregate throughput. Each of the nine candidate policies retains its prescribed 251904-transition budget.

No learning configurations, checkpoint-selection rules or evaluation criteria are changed by the worker scheduling decision.

Training outcomes: [PENDING RUN: EXP-7F].

### EXP-7F — Factorial action-space recovery outcome (18 December 2026)

All nine candidate LSTM PPO policies completed their prescribed 251904-transition budgets, contributing 2267136 additional training transitions and 7.242 aggregate worker-hours.

Training implementation commit: `446c270dc81a3694ef27720e847a04ca6a587ed2`.

Evaluation and analysis commit: `9fd4d9c0c938a03819a0d771825d6ab8f5ce99dd`.

Results directory: `results/processed/EXP-7F/factorial_comparison/20261218T140248810426Z`.

The factorial comparison comprised 960 episodes and 437236 observed simulator decisions, including the three historical F0 controls.

Mean validation TIR was 61.9375%, 61.6389%, 55.4144% and 61.0417% for F0–F3, respectively. Corresponding TBR70 values were 32.8333%, 26.1736%, 36.4640% and 30.2118%.

F1 reduced mean TBR70 by 6.6597 percentage points relative to F0 but reduced mean TIR by 0.2986 percentage points. F3 reduced mean TBR70 by 2.6215 percentage points but reduced mean TIR by 0.8958 percentage points.

Four physiological terminations occurred in F2 seed 7203. Missing-horizon sensitivity bounds did not reverse the conclusion that F2 produced greater hypoglycaemic exposure than F0.

No policy met the population competence criteria under either the original or common-random comparator definition. The prespecified advancement decision was negative.

Trajectory inspection established that none of the 57358 final-policy decisions from the expanded-action F2 and F3 conditions exceeded the original action ceiling. No final-policy exact boundary saturation was observed across the twelve policies.

Mean within-episode action CV on adult#004 was 2.0005%, 2.4713%, 1.6493% and 0.8957% for F0–F3. The expanded exponential representation therefore did not resolve the weak action-modulation problem.

F1 exhibited improved logged training rewards and fewer shortened training episodes, but validation results indicated a patient-specific hypoglycaemia–hyperglycaemia trade-off rather than successful population recovery.

Both diagnostic archives passed integrity checks. All eight processed-output hashes and 24 raw episode/trajectory hashes, including historical controls, matched. Episode TIR, TBR70 and mean applied insulin were independently recalculated from trajectories with AI assistance.

Further action-space expansion is not supported by the observed final-policy behaviour.

The original held-out experiment remains frozen. EXP-7F is an exploratory recovery experiment and does not establish clinical efficacy or simulator controller safety.

Local version-controlled regeneration of additional mechanism diagnostics: [PENDING].

### EXP-7G — Patient-relative action recovery (18 December 2026)

The EXP-7F factorial investigation established that none of the expanded-action final-policy validation decisions exceeded the original action ceiling. This motivates investigating patient-specific action calibration rather than further expansion of action authority.

EXP-7G introduces a patient-relative affine action representation using a static nominal basal derived from the installed simulator's virtual-patient parameters.

The nominal setting is rebound at each patient reset. No dynamic hidden physiological states, meal information or glucose outcomes are used to estimate this setting.

The nominal setting constitutes additional privileged simulator-derived information and changes the controller's information assumptions relative to the original study.

The relative multiplier range is fixed at zero to two, with the normalised midpoint corresponding to the nominal basal. The original absolute-action ceiling is retained as an experimental guard.

The original EXP-7D MLP policies with seeds 7201–7203 serve as matched controls. Architecture, observation representation, reward, PPO hyperparameters, patient/scenario partitions and checkpoint-selection rules remain unchanged.

Three new policies are planned, each with 251904 training transitions, for a combined budget of 755712 transitions.

The original population competence criteria are retained. A constant nominal-basal comparator will additionally establish whether learning contributes beyond static patient-specific calibration.

Advancement requires competence across all three predetermined seeds and higher TIR without increased TBR70 relative to the constant nominal-basal comparator.

The original held-out experiments remain frozen. No new test-cohort evaluations will be conducted if this recovery experiment fails its validation advancement criteria.

Static parameter audit, implementation tests and configuration verification: [PENDING].

Training and evaluation: [PENDING RUN: EXP-7G].

### EXP-7G — Patient-relative action recovery outcome (19 December 2026)

All three patient-relative MLP PPO candidates completed their prescribed 251904-transition training budgets, contributing 755712 additional transitions and 8.48196 aggregate worker-hours.

Training commit: `b7668328d8b95a5051b0a1a7140840b60d631967`.

Evaluation and analysis commit: `054a48d29d49ee5c179c28adbb758c0e2b6838df`.

Results directory: `results/processed/EXP-7G/patient_relative_comparison/20261218T234424535617Z`.

The comparison contained 500 episodes and 237005 observed simulator decisions, including historical absolute-action controls and 20 independently executed constant nominal-basal episodes.

Patient-relative PPO achieved mean observed-time validation TIR of 49.0286%, compared with 64.9028% for matched absolute-action PPO and 33.9063% for constant nominal-basal control.

Observed TBR70 and TBR54 were zero for all three patient-relative policies. However, mean TAR180 increased to 50.9714%, and ten physiological terminations occurred under seed 7202.

Seeds 7201 and 7203 improved TIR relative to the constant nominal comparator by 30.5000 and 21.4896 percentage points, respectively, without increasing observed TBR70.

Seed 7202 reduced TIR relative to nominal control by 6.6227 percentage points and terminated all ten validation episodes on adult#004 due to simulated BG exceeding the upper termination boundary.

The missing-horizon sensitivity analysis yielded pooled relative-policy TIR bounds of 46.0972–56.4965% and TBR70 bounds of 0–10.3993%.

Mean relative action multipliers were similar across the two validation patients within each training seed. Seeds 7201 and 7203 learned higher average relative actions, whereas seed 7202 learned substantially lower relative actions.

Training logs showed improved rolling episode rewards for seeds 7201 and 7203 but deteriorating rewards and 188 shortened training episodes for seed 7202.

No policy passed the prespecified population competence criteria. Two of three policies outperformed the constant nominal-basal comparator. The advancement decision was negative.

The patient-relative representation supplied privileged static simulator-derived information. Its zero-to-two multiplier range also restricted the maximum physical action compared with the original absolute representation. These differences limit attribution of outcomes exclusively to PPO learning or physiological calibration.

Both diagnostic archives passed integrity checks. Eight processed-output hashes and twelve raw trajectory/episode hashes matched. Glucose-range metrics and applied-action means were independently recalculated with AI assistance.

No EXP-7G test-cohort evaluation was conducted.

The experiment demonstrates that patient-specific calibration changes the simulated glucose-regulation trade-off but does not reliably recover competent population-trained PPO control under the tested formulation.

Proposed project decision: terminate further baseline recovery and retain all original frozen held-out results. Remaining work will prioritise failure-mechanism analysis, figure generation, reproducibility and scientific reporting.

### EXP-7H — Final training-budget sensitivity experiment (19 December 2026)

Previous baseline recovery experiments investigated temporal representation, credit assignment, nonlinear action mapping, action authority and patient-specific calibration. None restored consistent population-control competence under the tested training budgets.

A remaining alternative explanation is insufficient training duration. EXP-7H will investigate whether an eightfold increase in environment interactions improves the performance of the previously evaluated EXP-7F F1 configuration.

F1 was selected using exploratory development results because it reduced validation hypoglycaemia across the three matched training seeds, improved mean logged training reward and retained full validation episode completion without additional privileged patient information.

Three policies will be trained from scratch using seeds 7201, 7202 and 7203. Each policy will receive 2015232 environment transitions, corresponding to 984 complete PPO rollouts.

The original F1 configurations and completed 251904-transition runs constitute the historical matched controls. Architecture, action transformation, initialisation, reward, PPO hyperparameters, observations, patient and scenario partitions and validation procedures remain unchanged.

The total additional training budget is 6045696 transitions.

Final checkpoints will be evaluated using the existing adult validation patients and scenarios. The original competence criteria and both mapping-specific and common-random learning comparisons will be retained.

This is an exploratory training-budget sensitivity experiment, not a new confirmatory held-out experiment. Selection of F1 was informed by previous development outcomes.

No additional recovery configurations or training-budget increases are planned after EXP-7H. If the candidates fail competence, baseline recovery will close without new test-cohort evaluation.

The original frozen deferral investigation remains unchanged.

Configuration verification and source audit: [PENDING].

Training and validation results: [PENDING RUN: EXP-7H].

### EXP-7H — Extended-budget training completion (20 December 2026)

All three predetermined F1 extended-budget PPO policies completed their prescribed 2015232 environment transitions.

Training run identifiers and runtimes:

- Seed 7201: `20261219T150719019551Z`, 23347.330987 seconds.
- Seed 7202: `20261219T150724700246Z`, 23275.127632 seconds.
- Seed 7203: `20261219T213636487398Z`, 19772.013248 seconds.

Total additional training transitions: 6045696.

Aggregate training runtime: 66394.471867 seconds (18.44291 worker-hours).

All three training summaries reported `final_model.zip` as the final checkpoint.

The extended training budget was exactly eight times that of the historical EXP-7F F1 controls.

Checkpoint integrity, saved configuration equivalence and training provenance audit: [PENDING].

Validation performance and final competence decision: [PENDING RUN: EXP-7H].

No additional training configurations or hyperparameter changes were introduced.
### EXP-7H — Extended-budget sensitivity results (20 December 2026)

Analysis revision: `d96c36b`.

Processed results: `results/processed/EXP-7H/budget_comparison/20261220T231621852945Z`.

All three extended-budget F1 policies completed 2015232 training transitions, representing an eightfold increase over the matched historical EXP-7F F1 controls. Total additional training transitions were 6045696, with approximately 18.44 aggregate worker-hours.

The training provenance audit passed for all three seeds. Nine new analysis regression tests passed. Cross-condition source inspection identified patient-relative calibration changes introduced during EXP-7G, which remain inactive under the absolute-action F1 configuration.

Mean validation outcomes across the three training seeds:

- TIR: 61.638889% to 61.479167% (−0.159722 percentage points).
- TBR70: 26.173611% to 24.364583% (−1.809028 percentage points).
- TBR54: 18.055556% to 16.447917% (−1.607639 percentage points).
- Physiological terminations: zero in both conditions.
- Episode completion: 100% in both conditions.

No training seed simultaneously improved TIR and reduced TBR70.

All three extended-budget policies failed the predetermined competence criteria. Worst-patient TBR70 was 38.895833%, 45.500000% and 61.791667% for seeds 7201, 7202 and 7203, respectively.

Patient-specific failure persisted: all observed hypoglycaemia among the extended-budget final-policy validation episodes occurred in adult#004.

Final rolling training rewards deteriorated relative to the short-budget endpoints for all three seeds. Learned Gaussian exploration standard deviations decreased substantially, while deterministic within-episode action variability increased.

The extended training budget did not resolve population-level controller incompetence under the investigated formulation.

Advancement decision: False. Competent policies: 0/3.

Decision: terminate baseline recovery and retain the original frozen held-out investigation as the primary experimental study. Report subsequent recovery experiments as exploratory failure analysis. Do not select a recovered checkpoint for held-out evaluation.

Independent raw-result and processed-output integrity audit: [PENDING].
### EXP-7H — Independent result integrity verification

The full regression suite passed following implementation of the extended-budget analysis.

Both EXP-7H archives passed ZIP integrity verification. All 12 processed-output SHA-256 hashes and all 18 extended-budget raw-file SHA-256 hashes matched the recorded analysis provenance.

Independent recalculation from 115200 raw evaluation decisions across 240 episodes reproduced the recorded TIR, TBR70, TBR54 and mean applied insulin rates to floating-point precision.

No duplicate decision records or episode-length discrepancies were identified. Raw extended-budget episode records matched the corresponding processed records.

All 12594 completed training episode records contained only the six prescribed training patients and scenario seeds within the training bank.

All 240 short-to-long evaluation episode pairs matched on patient identity, scenario seed, initial glucose and component random seeds. Initial PPO, random and reference controller episode-level TIR values were identical across budget conditions.

Across 28800 extended-budget final-policy evaluation decisions, requested basal insulin rates ranged from 0.029853746 to 0.053007243 U/min. No requested actions reached either action-space boundary.

These results provide further evidence against direct final-policy action saturation as the primary explanation for the observed baseline failure.

Independent extended-budget result integrity verification: passed.

Limitations: historical raw trajectories, the original preflight specification hashes and checkpoint execution were not independently reverified in this audit. The full regression suite outcome was reported by the researcher.

## 2026-12-21 — Recovery experiment consolidation completed

**Analysis:** RECOVERY-SUMMARY

**Analysis commit:** `7135e96cd275162326150aefdc9b0834b31ed801`

**Output directory:** `results/processed/RECOVERY-SUMMARY/20261220T235939678855Z`

The recovery experiments EXP-7B, EXP-7D, EXP-7E, EXP-7F, EXP-7G and EXP-7H were consolidated into a common numerical evidence register. Historical controls were deduplicated using training-run identities and checkpoint hashes. Initial and final checkpoint integrity, training budgets, training provenance, patient–scenario pairing and reused evaluation outcomes were checked.

The consolidation identified 30 unique trained policies, 12,847,104 training transitions and 60.649583 training worker-hours. The unique final-policy validation dataset contains 600 episodes. Twenty-three matched intervention contrasts were calculated.

All 13 consolidation unit tests and the full regression suite passed. Independent inspection of the exported archive confirmed ZIP integrity, all 11 registered output hashes and the absence of duplicate policy–patient–scenario records in the unique validation dataset.

None of the 30 recovery policies satisfied the complete competence criteria. Increasing the training budget eightfold reduced mean observed TBR70 by 1.809028 percentage points but reduced mean TIR by 0.159722 percentage points relative to the matched short-budget controls.

Patient-relative action calibration eliminated observed hypoglycaemia but reduced mean TIR by 15.874220 percentage points and resulted in ten premature terminations. These outcomes do not demonstrate successful controller recovery.

EXP-7B lacks a historical processed-output hash register; this limitation is retained in the source audit. No retrospective historical hash verification is claimed.

The recovery investigation is treated as exploratory development analysis. No recovery policy is advanced to held-out population testing. Subsequent work will focus on descriptive failure-mechanism analysis, reproducibility, publication figures and manuscript preparation.

### 2026-12-21 — Recovery mechanism analysis completed

Completed the consolidated action-dynamics and learning-dynamics analysis across the 30 unique recovery policies from EXP-7B and EXP-7D–H.

The analysis uses the original evaluation trajectories and training logs identified through the recovery provenance register. Historical controls are deduplicated, and no additional simulator evaluations or policy training were performed.

The learning-analysis integration check successfully processed all 30 policies and 6,273 recorded rollout iterations. All 17 targeted mechanism-analysis regression tests passed.

The first successful end-to-end mechanism-analysis run was saved to `results/processed/RECOVERY-MECHANISMS/20261221T003521248525Z`, containing 600 unique validation episodes and 284,763 observed decisions.

Integration corrections addressed trajectory-count exception handling, canonical training-run path resolution, historical EXP-7B progress filenames and the nested PPO configuration structure. The final correction was committed and pushed as `96fed9f`.

The diagnostics identify heterogeneous controller failure modes, including near-constant insulin delivery, negative CGM–action associations, insufficient modulation despite strong positive correlations, and patient-dependent dosing discrepancies relative to the privileged reference controller.

All 27 absolute-mapping recovery policies exhibited observed hypoglycaemia in adult004 and higher mean episode-level insulin delivery ratios relative to the paired reference. Patient-relative mappings eliminated observed hypoglycaemia but did not recover adequate regulation.

These findings are exploratory and descriptive. Closed-loop action–glucose associations are not causal estimates, reference insulin delivery is not a direct measurement of physiological requirements, and incomplete episodes constrain interpretation.

Recovery training and simulator evaluation are closed. Remaining computational work consists of publication figure and table generation, output verification, and the final reproducibility audit.

Independent verification of the final committed mechanism-analysis output hashes remains pending.

### 2026-12-21 — Final recovery mechanism integrity and statistical verification

#### Objective

Verify the integrity, provenance, statistical structure and numerical
consistency of the completed exploratory recovery analysis before
publication figure and table generation.

No additional policy training, simulator evaluation, threshold calibration,
checkpoint selection or held-out population evaluation was performed.

#### Verified analysis sources

Final mechanism analysis:

`results/processed/RECOVERY-MECHANISMS/20261221T005607530988Z`

Recorded mechanism implementation commit:

`96fed9f7cf2f9d0efe69f428e2e69cadba8439ae`

Mechanism provenance SHA-256:

`4f9a7898a0608341fc7a1d23d8ece01c600b225e56c3ed6435519dfd165b545e`

Recovery summary:

`results/processed/RECOVERY-SUMMARY/20261220T235939678855Z`

Recorded recovery summary implementation commit:

`7135e96cd275162326150aefdc9b0834b31ed801`

Recovery evidence register SHA-256:

`730e75eae0d66fa35145539804229f51404a40728d8998997e8a0ceb4b9a3f56`

#### Verification implementation

Added two offline verification scripts:

- `scripts/verify_recovery_mechanisms.py`
- `scripts/verify_recovery_statistics.py`

The integrity verifier checks the pinned analysis provenance,
configuration hashes, recovery evidence register, registered output
hashes and the mechanism implementation against its recorded commit.

The statistical verifier checks policy uniqueness, validation grids,
scenario pairing, partition disjointness, observed and bounded glucose
metrics, equal-episode aggregation, termination accounting, competence
classification, patient-specific action summaries, insulin delivery
ratios, PPO rollout sequences and learning-window aggregation.

Execution:

`python -m scripts.verify_recovery_mechanisms`

`python -m scripts.verify_recovery_statistics`

Both scripts completed successfully.

#### Integrity results

- Mechanism output hashes verified: 8/8.
- Recovery summary output hashes verified: 11/11.
- Mechanism and recovery summary configuration hashes verified.
- Recovery evidence register hash verified.
- Mechanism analysis script and configuration unchanged relative
  to the recorded mechanism implementation commit.
- All eight numerical CSV outputs were byte-identical between
  the earlier mechanism run `20261221T003521248525Z` and the
  final post-correction run `20261221T005607530988Z`.

The final post-correction run is adopted as the publication source.

#### Verified computational expenditure

| Experiment | Unique policies | Transitions | Worker-hours |
|---|---:|---:|---:|
| EXP-7B | 2 | 503808 | 2.910527 |
| EXP-7D | 10 | 2519040 | 14.286500 |
| EXP-7E | 3 | 755712 | 9.285659 |
| EXP-7F | 9 | 2267136 | 7.242028 |
| EXP-7G | 3 | 755712 | 8.481959 |
| EXP-7H | 3 | 6045696 | 18.442909 |
| Total | 30 | 12847104 | 60.649583 |

Worker-hours represent summed recorded training process runtimes.
Concurrent execution means that these values must be distinguished
from elapsed wall-clock time and CPU core-hours.

All 30 policy identifiers, training-run paths and registered final
checkpoint hashes were unique.

#### Validation structure

- Validation patients: adult#004 and adult#005.
- Scenario seeds per patient: 10.
- Episodes per policy: 20.
- Total validation episodes: 600.
- Maximum possible decisions: 288000.
- Observed decisions: 284763.
- Missing decisions: 3237.
- Aggregate completion: 98.876042%.
- Prematurely terminated episodes: 14.

The full policy-patient-scenario Cartesian product was verified.
Recorded initial BG and component seeds were consistent across paired
validation scenarios.

Patient and scenario manifests were disjoint across training,
validation and test partitions.

Observed TIR, TBR70, TBR54, TAR180 and TAR250 were recalculated
from saved episode counts. Range partition identities, severe-event
subset relationships and missing-horizon sensitivity bounds passed.

Policy-level outcomes were verified using equal episode weighting.
Worst-patient TBR70 and termination accounting were independently
recalculated from the episode records.

#### Competence breakdown

| Criterion | Policies passing |
|---|---:|
| TIR >= 70% | 1/30 |
| TBR70 <= 10% | 3/30 |
| Worst-patient TBR70 <= 20% | 3/30 |
| Zero terminations | 28/30 |
| Full completion | 28/30 |
| Higher TIR than initial checkpoint | 10/30 |
| Higher TIR than mapping-specific random controller | 18/30 |
| Both pooled glucose thresholds | 0/30 |
| Complete mapping-specific competence criteria | 0/30 |

No policy simultaneously met the pooled TIR and TBR70 thresholds,
even before applying the additional competence requirements.

Only ten policies improved observed validation TIR relative to their
initial policy. This outcome motivates discussion of the relationship
between the discounted training objective and the evaluation metrics.
It does not independently demonstrate unsuccessful reward optimisation.

The competence criteria are experimental definitions for this study
and do not establish clinical safety.

#### Action and learning diagnostics

The 60 patient-policy summary records were verified against the
600 episode-level action diagnostic records.

Checks included valid episode counts, action coefficient of variation,
CGM-action slope scaling, applied insulin rate agreement, paired
PPO/reference rate ratios and termination accounting.

No validation episode had exactly identical minimum and maximum
applied insulin rates. Near-constant behaviour must therefore be
distinguished from exactly constant output.

All 27 absolute-mapping policies exhibited nonzero observed TBR70
in adult#004 and a mean episode-level PPO/reference insulin delivery
rate ratio above one.

The observed ratio range was 1.309234 to 3.013581.

All three patient-relative policies exhibited zero observed TBR70
in both validation adults. However, seed 7202 terminated prematurely
in all ten adult#004 scenarios, with mean completion of 37.604167%
and a mean PPO/reference delivery ratio of 0.104904.

These findings are descriptive. The reference controller uses
privileged information and its delivery rate does not directly
measure physiological insulin requirements. Paired closed-loop
trajectories can differ in experienced states and observed durations.

The complete recorded PPO training progress consisted of 6273
rollout iterations across 30 unique policies.

- Standard training budget: 123 iterations per policy.
- Extended training budget: 984 iterations per policy.

Recorded timestep sequences and first/last 20-row learning summaries
were verified.

#### Remaining limitations and next steps

These checks establish integrity and internal numerical consistency
of the processed recovery evidence.

Independent verification of the original raw trajectory files,
training logs and checkpoint bytes remains part of the final
reproducibility audit.

The historical absence of contemporaneous EXP-7B processed-output
hashes remains documented.

The recovery investigation remains exploratory. No recovery policy
will be advanced to held-out population evaluation.

Next steps are regression testing of the verification implementation,
publication figure and table generation, final archive verification
and computational freeze.

### 2026-12-21 — Recovery verification regression testing

Implemented `tests/test_recovery_verification.py` to test the
integrity and statistical verification utilities.

Thirty additional regression tests cover:

- SHA-256 integrity and deliberate file modification.
- Missing and incomplete output registers.
- Floating-point tolerance and undefined numerical values.
- Duplicate and missing experimental identifiers.
- Glucose-range accounting and sensitivity bounds.
- Equal-episode versus decision-weighted aggregation.
- Worst-patient outcomes and termination accounting.
- Recovery competence classification.

Synthetic observations with independently specified mathematical
outcomes were used to test valid and deliberately corrupted inputs.

Targeted verification suite: 30/30 tests passed.

The complete regression suite was executed twice:

- 407 tests passed in 20.092 seconds.
- 407 tests passed in 35.879 seconds.

The processed recovery-mechanism verification stage is complete.

Remaining computational work consists of publication figure and table
generation, raw evidence verification, repository organisation and
the final computational freeze.

No experimental design, training configuration, checkpoint,
evaluation policy or decision threshold was changed.

---

## 22 December 2026 — Publication figures and numerical evidence verification

### Purpose

Consolidate publication evidence following closure of the main
held-out investigation and exploratory recovery experiments.

No additional policy training, simulator evaluation, checkpoint
selection or threshold optimisation was undertaken.

### Publication source verification

The existing publication configuration and pinned source
manifest were verified successfully.

All 62 registered publication source files passed the recorded
file-size and SHA-256 checks.

The supplementary Pendulum learning-curve registry was retained
separately from the original publication manifest.

### Main checkpoint verification

The 25 final EXP-1 PPO checkpoints were checked against the
registered checkpoint index.

All 25 checkpoint hashes matched their registered values.

Verified design:

- Five ensembles.
- Five members per ensemble.
- Training seeds 1001–1025.
- One designated single-policy comparator per ensemble.
- 250,000 requested transitions per policy.
- 251,904 actual transitions per policy.
- 6,297,600 total training transitions.
- 21.072058 cumulative main-training worker-hours.

The verification report was saved under:

results/processed/PUBLICATION/verification/main_checkpoint_verification.json

### Publication figure verification

All eight main figures and three supplementary trajectory
figures passed provenance verification.

The checks covered recorded source inputs, plotting scripts,
publication utilities, configuration, source manifest and
PDF, SVG and PNG exports.

A total of 11 figure records and 33 exported figure files
passed verification.

The verification report was saved under:

results/processed/PUBLICATION/verification/figure_verification.json

### Numerical publication tables

The publication evidence table generator was executed
successfully.

An initial provenance-writing error was identified because
the SHA-256 utility expected a pathlib.Path object rather
than a string.

The script path was corrected using Path(__file__).resolve(),
and the generator was rerun successfully.

The correction affected provenance recording only.
No experimental results or statistical estimands were changed.

The primary paired contrasts were independently recalculated
from the ensemble-level summaries and checked against the
archived processed results.

The exploratory recovery effect means were recalculated from
paired training-seed comparisons.

The glucose outcome partition identity was verified for the
reported recovery differences:

delta TIR + delta TBR70 + delta TAR180 = 0.

### Primary paired results

| Cohort | Delta TBR70 (pp) | Between-ensemble SD (pp) | Delta deferral (pp) | Within tolerance | Wins |
|---|---:|---:|---:|---:|---:|
| Adult | 3.271439 | 3.184053 | -3.962391 | 2/5 | 1/5 |
| Adolescent | 1.489637 | 2.559317 | 3.750398 | 2/5 | 1/5 |
| Child | -0.462896 | 4.639794 | 11.160196 | 0/5 | 2/5 |

Differences are disagreement-guided deferral minus random
deferral. Negative TBR70 differences favour disagreement.

The intervention-rate mismatch and premature termination
limitations remain unchanged.

### Exploratory recovery interpretation

The relative action parameterisation in EXP-7G reduced
observed TBR70 by 31.597222 percentage points relative to
the absolute action configuration.

This was accompanied by an increase in TAR180 of 47.471442
percentage points and a reduction in TIR of 15.874220
percentage points.

The reduction in hypoglycaemic exposure therefore did not
establish improved overall glucose regulation.

### Remaining tasks

- Complete benchmark reproduction and settings tables.
- Complete consolidated computational expenditure reporting.
- Verify the final dependency environment.
- Execute the final regression suite.
- Complete repository and supplementary material preparation.
- Review licensing and third-party acknowledgements.
- Verify clean reconstruction and archive integrity.
- Record the final computational freeze revision.

The computational freeze has not yet been declared.

---

## 22 December 2026 — Benchmark reproduction tables and final regression

### Benchmark reproduction

The reproduction table generator completed successfully.

The registered EXP-R evaluation files were independently
checked against their recorded hashes.

All three PPO training seeds and the random baseline were
evaluated using the same 750 initial-state seeds.

Each evaluation episode contained 200 environment steps.

| Policy | Mean return | Episode SD |
|---|---:|---:|
| Zoo reference | -172.225000 | 104.159000 |
| Random | -1221.495788 | 280.766076 |
| PPO 101 | -172.982266 | 113.163638 |
| PPO 201 | -184.392809 | 141.092703 |
| PPO 301 | -172.675476 | 109.536584 |

The aggregate mean across independently trained PPO
policies was -176.683517.

The between-training-seed sample SD was 6.678204.

The relative absolute discrepancy from the published
Zoo mean was 2.588774%.

The mean paired improvement over the random baseline
was 1044.812271 return units.

The published episode-level SD and reproduced
between-training-seed SD describe different sources
of variation.

Successful Pendulum reproduction does not establish
competent glucose control.

### Consolidated training expenditure

| Stage | Policies | Transitions | Worker-hours |
|---|---:|---:|---:|
| Pendulum | 3 | 307200 | 0.070213 |
| Main glucose | 25 | 6297600 | 21.072058 |
| Recovery | 30 | 12847104 | 60.649583 |
| Total | 58 | 19451904 | 81.791853 |

These totals cover the consolidated experimental
training runs and exclude development pilots and
separate evaluation workloads.

Worker-hours represent cumulative recorded training
runtime, not elapsed calendar time.

### Experimental environment

- CPU: Intel Core i7-13700H
- Python: 3.11.9
- PyTorch: 2.3.1+cpu
- Stable-Baselines3: 2.3.2
- Gymnasium: 0.29.1
- SimGlucose: 0.2.11
- Zoo revision:
  e06914e9835b8f3233b18d59943b1464b89ddb90
- Main training revision:
  1048c789ff019f890f27c28e5fba896af1fe0677

Patient manifest verification confirmed:

- Six training patients.
- Two validation patients.
- Twenty-two held-out patients.
- Thirty unique patients across partitions.

Patient and scenario partition disjointness checks passed.

### Final regression testing

Command:

python -m unittest discover -s tests -v

Results:

- Tests executed: 407
- Runtime: 25.414 seconds
- Exit code: 0
- Result: OK

The installed Python version was verified as 3.11.9.

The dependency compatibility check returned:

No broken requirements found.

The initial dependency comparison found no changed
application dependencies. The only omitted entries
were pip and setuptools, which are excluded by
default pip freeze behaviour on Python 3.11.

Full dependency comparison using pip freeze --all
remains pending confirmation.

### Generated artefacts

results/processed/PUBLICATION/reproduction_tables/

- T1_settings.csv
- T1_settings.tex
- T2a_benchmark.csv
- T2a_benchmark.tex
- T4_compute.csv
- T4_compute.tex
- T4b_environment.csv
- T4b_environment.tex
- reproduction_table_provenance.json

### Status

Experimental training and evaluation remain closed.

Publication figures and numerical evidence have been
generated successfully.

Remaining work concerns repository preparation,
licensing, documentation, archival integrity and
independent environment reconstruction.

The final computational freeze has not yet been declared.
---

## 22 December 2026 — Experimental and numerical closure

### Status

The experimental programme and planned numerical analysis
are complete.

No additional policy training, reward modification,
hyperparameter tuning, checkpoint selection, threshold
calibration or held-out simulator evaluations are planned.

Subsequent work will focus on manuscript preparation,
literature synthesis, reproducibility documentation and
submission packaging.

### Final evidence verification

The registered publication source files passed SHA-256
verification.

The final raw-evidence audit confirmed:

- 59 held-out evaluation jobs.
- 12,980 held-out episode records.
- 177 verified held-out raw evidence files.
- 30 verified recovery policy checkpoints.
- 21 verified numerical evidence table outputs.
- Eight verified reproduction table outputs.

The main checkpoint verification separately confirmed
25 unique original PPO checkpoints.

All 11 publication figures and their 33 exported files
passed provenance verification.

### Dependency verification

The original dependency environment matched the recorded
requirements-lock.txt using an order-independent comparison
of pip freeze --all output.

No broken package requirements were identified.

### Independent environment reconstruction

A separate Python 3.11.9 virtual environment was created
using:

    py -3.11 -m venv .venv-repro

Dependencies were installed using:

    .venv-repro\Scripts\python.exe -m pip install -r requirements.txt

Installation completed successfully.

The reconstructed environment passed dependency checks
and imported the required RL, simulation and numerical
packages.

Verified package versions included:

- PyTorch 2.3.1+cpu.
- Stable-Baselines3 2.3.2.
- Gymnasium 0.29.1.

### Regression testing

Original environment:

- Tests executed: 407.
- Tests passed: 407.
- Runtime: 25.414 seconds.
- Exit code: 0.

Reconstructed environment:

- Tests executed: 407.
- Tests passed: 407.
- Runtime: 48.543 seconds.
- Exit code: 0.

The reconstructed virtual environment used the existing
experimental working tree. A separate clean repository
checkout remains part of final submission verification.

### Scientific conclusions and limitations

The documented PPO benchmark was successfully reproduced
within approximately 2.59% of the published mean.

The subsequent glucose-control experiment demonstrated
learning but failed the original baseline competence
criteria.

Disagreement-guided deferral did not establish a reliable
advantage over random deferral under the investigated
conditions.

Realised intervention-rate mismatch, premature episode
termination and inadequate baseline competence constrain
the interpretation of the primary comparison.

The exploratory recovery experiments remain separate
from the original held-out investigation.

No recovery condition satisfied all established
competence criteria.

All results concern simulated virtual patients.
No clinical safety or effectiveness claims are made.

### Remaining submission tasks

- Literature synthesis and manuscript preparation.
- Final README and attribution review.
- Experimental archive distribution.
- Supplementary submission packaging.
- Independent clean-checkout verification.
- Final submission commit and repository accessibility.
- Generative AI and collaboration disclosures.

Experimental and numerical analysis is closed.
The final submission revision remains pending.
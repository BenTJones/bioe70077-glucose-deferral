# Research log

**Module:** BIOE70077 — Reinforcement Learning for Bioengineers  
**Institution:** Imperial College London  
**Working title:** Does Policy Disagreement Improve Intervention Allocation Under Population Shift? A Virtual-Patient Study of RL for Glucose Control.  
**Last updated:** 2026-12-05  
**Status:** Pendulum baseline reproduction executed; evidence archival pending. Glucose-control implementation next.

## 1. Scope and record conventions

**Coursework task:** For a fixed PPO ensemble, does disagreement-guided deferral to the same reference controller reduce simulated hypoglycaemia relative to ungated control and random deferral at comparable realised intervention rates on unseen virtual patient cohorts?

The candidate contribution is a controlled investigation of intervention allocation under population shift, not a new PPO optimisation algorithm. Disagreement is a proxy, not calibrated epistemic uncertainty. All glucose experiments are simulation-only; no clinical safety or treatment claims are made.

- `[PENDING]`: work or decision not completed; `[VERIFY]`: evidence or claim requiring confirmation.
- This is a consolidated record; Git retains earlier revisions. Preserve failed runs, negative results, deviations and original raw outputs.
- `protocol.md` and committed experiment configurations define experimental methods; this log records execution, findings and decisions. Proposed main-study settings below are not a frozen protocol.
- Every reported result must be traceable to a logged run, with configuration, seed, code revision, dependencies, hardware, runtime and raw evidence.

### Experiment register

| ID | Purpose | Status |
|---|---|---|
| EXP-R | Documented Zoo Pendulum PPO reproduction | Training and evaluation complete; archival and figures pending |
| EXP-0 | Simulator verification and glucose PPO pilot | Installation/API/smoke checks passed; adapter and pilot pending |
| EXP-1 | Independent PPO ensemble training | Pending |
| EXP-2 | Adult validation and gate calibration | Pending |
| EXP-3 | Held-out adult and shifted-cohort evaluation | Pending |
| EXP-4 | Realised-rate comparison | Pending |
| EXP-5 | Disagreement and failure-mechanism analysis | Pending |
| EXP-6 | Robustness and sensitivity analysis | Pending |

## 2. Software, hardware and provenance (30 November–5 December)

### Repository checkpoints

Repository: `https://github.com/BenTJones/bioe70077-glucose-deferral`, branch `main`.

| Commit | Recorded milestone |
|---|---|
| `349ad53` | Initial repository; push confirmed |
| `a193407` | PPO environment and trajectory verification; push confirmed |
| `a695137` | Post-Zoo regression and dependency checkpoint; push confirmed |
| `[VERIFY]` | EXP-R training implementation (retrieve from run metadata) |
| `[VERIFY]` | Corrected evaluator and final EXP-R evidence commits |

Inherited packages and the upstream Zoo clone are kept separate from project-specific code. `.venv/`, `scratch/`, large checkpoints and the coursework paper are excluded from Git. Review logs for personal paths before public release. Preserve original records privately if redaction is required.

### Hardware and verified software stack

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

## 3. EXP-0 — Simulator audit and engineering checks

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
- Default reward is the reduction in consecutive CGM-derived risk (previous risk minus current risk). Do not expose latent simulator state or simulated BG to learned policies through `info`.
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

**Interpretation:** functional execution and recorded trajectory equivalence established for one patient, seed and fixed action sequence. No independent statistical replicates, effective glucose control or general determinism established. Runtime was not controlled for system load; differences cannot be attributed to package changes. Simulator-only throughput is not PPO training throughput. Exact smoke execution commits [VERIFY]. Reserve the previously inspected adult#001 and seed 42 for development, not held-out testing (split manifest pending).

**EXP-0 status:** engineering milestone passed; common interface, multi-patient adapter, fallback equivalence and glucose PPO pilot remain pending.

## 4. EXP-R preparation — PPO diagnostic and pinned benchmark (5 December)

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

## 5. EXP-R — Formal PPO benchmark reproduction (5 December)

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
| Other PPO settings | Inherited defaults; archive resolved configuration |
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

Training runner reported completion. Each rollout contains 4096 transitions; 25 complete buffers give 102,400 actual steps (2.4% above requested budget). Verify actual count for seed 101 from its summary.

| Final displayed training statistic | Seed 101 | Seed 201 | Seed 301 |
|---|---:|---:|---:|
| Actual steps | [VERIFY] | 102400 | 102400 |
| Recent mean return | [VERIFY] | -193 | -182 |
| Explained variance | [VERIFY] | 0.999 | 1.000 |
| Value loss | [VERIFY] | 0.156 | 0.068 |
| FPS | [VERIFY] | 1298 | 1384 |
| Logged elapsed time (s) | [VERIFY] | 78 | 73 |

These are rounded training-log values, not independent evaluation metrics or exact end-to-end runtimes. Retrieve `runtime_secs` from seed-specific training summaries. Seed 301's recent mean return improved from approximately -1260 at 4096 steps to -182 at 102400 steps. Seed 201 also showed substantial improvement. Full training curves require the complete monitor/log evidence.

Initial evaluation failed after saving random baseline episodes: `KeyError: 'episode_returns'` (column actually named `episode_return`). Code inspection also identified `determinstic` instead of `deterministic` in PPO prediction. Corrected evaluator subsequently produced all four policy summaries without a change to the intended design. No retraining was required. Failed-attempt archive path and evaluator correction commit [VERIFY].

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
| Between-training-seed sample SD (ddof=1) | 6.678204417450687 |
| Signed difference from Zoo reference | -4.458516828521795 |
| Absolute difference / reference magnitude | 2.59% |
| Mean improvement over random | 1044.812271 |
| Reduction in mean cumulative episode cost vs random | 85.54% |

The mean and SD were cross-checked arithmetically from the supplied three policy means. The percentage cost reduction is calculated as 100 × (1 − abs(PPO mean)/abs(random mean)); higher (less negative) return is better.

### Interpretation and limitations

All trained PPO policies outperformed random actions substantially on mean episode return. The reproduced mean was 4.459 return units below the documented reference. This supports descriptive reproduction of competent continuous-control performance. It does not demonstrate formal statistical equivalence: no equivalence margin was registered, the original reference is one trained model, and original training provenance and evaluation seeding differ or remain unknown. Episode SD and between-seed SD quantify distinct sources of variability. Three independent seeds limit inference. Pendulum performance does not establish glucose-control effectiveness.

No further benchmark tuning is planned. The substantive glucose-control contribution remains unevaluated.

### Evidence and remaining archival tasks

Run directory: `results/raw/EXP-R/20261205T173151765392Z/`. Contains `config.json`, `metadata.json`, seed-specific `training_summary.json` and `training_log` files, plus `evaluation/`:

- `random_baseline.csv`, `ppo_seed_101.csv`, `ppo_seed_201.csv`, `ppo_seed_301.csv`
- `policy_summary.csv`, `aggregate_summary.json`

Model directory: `results/checkpoints/EXP-R/20261205T173151765392Z/` (ignored by Git). Retain model hashes and provide marker-accessible links for large checkpoints rather than including them in the supplementary ZIP.

### Final training provenance

Training implementation commit:
`196ecea4a659e0ac6bcec19750df14de404ad832`

Evaluation correction commit: `e378ed6`.

Evaluation results commit: `200757a`.

| Seed | Actual training steps | Training runtime (s) | Final logged training return |
|---|---:|---:|---:|
| 101 | 102400 | 80.497571 | -216 |
| 201 | 102400 | 88.842411 | -193 |
| 301 | 102400 | 83.425599 | -182 |

Total training interactions: 307200.
Total recorded subprocess runtime: 252.765581 s.

All three training runs completed successfully and used
identical interaction budgets.

The recorded subprocess runtimes include training process
startup and model saving. They exclude independent evaluation
and subsequent model verification.

Final logged training returns are rounded rolling training
statistics and are distinct from held-out evaluation returns.


### Independent analysis and verification

Analysis script: `scripts/analyse_pendulum.py`.

Run ID: `20261205T173151765392Z`.

The analysis independently verified:

- Saved model SHA-256 hashes.
- Equal training budgets across all three policies.
- Matched evaluation initial observations.
- Episode-level means and standard deviations.
- Paired return differences relative to random actions.
- Agreement with the original evaluation summaries.

All 12 Zoo monitor CSVs and the corresponding resolved
training configurations and arguments were archived.

The initial analysis encountered an AttributeError because
json.load() was used to parse a string. Replacing it with
json.loads() resolved the monitor-header parsing error.

No experimental data, model parameters or evaluation
conditions were changed.

### Verified aggregate results

| Metric | Value |
|---|---:|
| Independent PPO training runs | 3 |
| Total training transitions | 307200 |
| Total training subprocess runtime (s) | 252.765581 |
| Mean evaluation return | -176.683517 |
| Between-seed sample SD | 6.678204 |
| Zoo reference mean | -172.225 |
| Signed reference discrepancy | -4.458517 |
| Relative reference discrepancy (%) | 2.588774 |
| Mean improvement over random | 1044.812271 |
| Mean cumulative cost reduction (%) | 85.535479 |

### Figures

Generated reproducibly using the archived experimental records:

- `analysis/exp_r_learning_curves.pdf`
- `analysis/exp_r_learning_curves.png`
- `analysis/exp_r_evaluation_returns.pdf`
- `analysis/exp_r_evaluation_returns.png`

Training curves use a rolling mean over 100 completed
episodes. All three training runs exhibited substantial
improvement and broadly stabilised returns.

Evaluation box plots demonstrate clear improvements over
random control, while retaining visibility of occasional
poor-performing episodes.

In particular, seed 201 exhibited an extreme negative
evaluation return despite competent average performance.
The underlying failure mechanism was not investigated.

This illustrates the limitations of relying solely on mean
performance when evaluating learned controllers. It does
not establish uncertainty or distribution shift as the
cause of individual poor outcomes.

### Conclusion

EXP-R is scientifically complete.

The inherited PPO implementation demonstrated effective
continuous-control learning and descriptive agreement with
the documented Zoo benchmark.

No additional Pendulum training or hyperparameter tuning
is planned.

Remaining submission-related tasks:
- Publish accessible model checkpoint links.
- Complete final source citations.
- Record final analysis commit.

Next experiment: EXP-0 multi-patient SimGlucose adapter
and glucose-control PPO pilot.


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

Candidate design: six adult training, two adult validation and two adult test patients; all ten adolescents and ten children test only. Exact patient IDs and disjoint scenario seed banks [PENDING]. Three independently trained members per ensemble; three independent ensembles as reduced-scale option (five target in playbook), subject to pilot budget and explicit justification. B/C/F/G use exactly the same frozen models and fallback. A vs B may have unequal training compute; acknowledge this or add compute-matched A+ if feasible.

Primary proposed outcome: simulated BG time below 70 mg/dL (TBR), paired C−F difference in percentage points, equally weighted by patient and reported separately by cohort. Supporting C−B contrast; G comparison and TIR/severe hyperglycaemia/completion trade-offs. Record TBR <54, TIR 70–180, TAR >180 and >250, intervention rates, return, exposure and completion. Define interval weighting, missing-time bounds and aggregation before test. With two held-out adults, report descriptive findings rather than population inference.

Use observable histories only; fit any normalisation on training data. Freeze checkpoint selection, thresholds and risk-score definition using development data. No test patient or scenario leakage. Report realised deferral rates, not just nominal targets. Verify random gate RNG is independent of scenario RNG. Test B=C when the gate never fires and C=D when it always fires, under identical fallback state and episode conditions.

**Protocol discrepancies requiring resolution before freeze:** the playbook specifies fixed validation-derived threshold/probability grids and descriptive common-support interpolation; earlier handoff proposed test-rate-only comparator calibration. The playbook specifies crossed patient/ensemble bootstrap as primary, whereas earlier handoff proposed patient-level intervals conditional on trained ensembles. Do not silently combine these approaches. Choose and document the primary estimand, matching procedure, tolerance and inference method before any held-out outcome inspection. Until resolved, neither is treated as frozen. No test-outcome threshold tuning.

### Next implementation steps

1. Implement the multi-patient adapter in `src/envs/simglucose_env.py` and a shared basal/bolus execution path without modifying inherited code. Audit units, clipping, meal timing and observation alignment.
2. Define patient and scenario manifests; test disjointness, reset/replay, exogenous disturbance equivalence, action bounds and observation leakage.
3. Run a glucose PPO pilot on training adults and evaluate on validation adults against random, zero-action and reference controllers. Assess meaningful glucose control, failure rates and actual training throughput; record go/no-go and budget rationale.
4. Implement independent ensemble training and the shared evaluator, disagreement, random and risk-score gates. Verify fallback equivalence, deferral accounting, normalisation freeze, termination and metrics using tests.
5. Freeze primary operating point, comparison grid, statistics and full protocol before held-out evaluation. Preserve all raw results, including failures and adverse/null outcomes.

## 7. Coursework compliance and milestones

The supplied brief, Section 4, specifies mandatory requirements; the log is supporting evidence, not a replacement for the required paper and supplementary materials.

| Mandatory requirement | Current evidence / outstanding work |
|---|---|
| Cited source paper and repository/version | Source pins recorded; verify full PPO, SB3, SimGlucose and related-work citations |
| Stated task or hypothesis | Working question defined; final protocol pending |
| Working baseline | Pendulum PPO demonstrated; glucose PPO baseline pending |
| Published result reproduction | EXP-R descriptive reproduction completed; archival/figures pending |
| Distinct original contribution | Planned allocation study; implementation and novelty verification pending |
| Controlled baseline/contribution comparison | EXP-R paired control completed; main-study comparisons pending |
| Quantitative and relevant qualitative evidence | EXP-R results recorded; glucose experiments and analyses pending |
| Critical discussion | EXP-R limitations recorded; main-study discussion pending |
| Complete paper within page limit | Pending |
| Supplementary folder and accessible repository | Repository created; final reproducible package pending |

### Submission and integrity checklist

- Confirm module-leader topic approval, exact Canvas deadline and latest brief. Brief Section 1 states Monday 11 January 2027; cover release date is inconsistent (13 January 2027). Do not publish private correspondence.
- Paper: 6–12 pages inclusive of figures/references, two columns, 15 required elements in order: title; author/CID/repo; abstract (150–250 words); keywords (4–6); introduction with numbered contributions; related work; methodology; experimental design; results; discussion; limitations; conclusion; code/data availability; acknowledgements; references.
- Submit `FirstName_LastName.pdf` and `FirstName_LastName_supplementary.zip`. Include code, run configs, raw results/logs, figure-generation scripts, final figures, dependency file, licence and attribution information. Link large datasets/checkpoints instead of bundling them. README must cover installation, versions, commands, seeds, hyperparameters, hardware/runtime, figure/table regeneration, limitations, attribution and contribution boundaries.
- Keep paper out of public repository until marked. Repository link on page one must work without login from deadline until marks returned; identify matching final submission commit/tag.
- Acknowledge actual generative AI use in paper and README, including tool/version, publisher, URL and purpose; disclose actual agents/plugins/MCP servers used, their builders, sources and roles. Acknowledge collaboration if applicable. No fabricated citations or results. Required confirmation: “I confirm that the submitted work is my own and that every reported result comes from my own logged runs.”
- Resolve parameter-data provenance/licences and exact-release licence evidence; verify related literature and contribution before claiming novelty.

| Target | Date / status |
|---|---|
| Software setup and benchmark execution | Complete as of 5 Dec; archival pending |
| Glucose pilot go/no-go | Proposed 9 Dec; confirm feasibility |
| Protocol freeze | 13 Dec 2026 |
| Experiment freeze | 3 Jan 2027 |
| Target submission | 8 Jan 2027 |
| Coursework deadline | 11 Jan 2027, exact time [VERIFY on Canvas] |

**Priority:** complete baseline evidence archival without further Pendulum tuning, then implement and test the glucose adapter. Cut optional extensions before required comparisons, independent repeats or reproducibility evidence.

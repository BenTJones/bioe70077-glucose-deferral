
## EXP-R: Documented PPO benchmark reproduction

### Objective

Reproduce competent Pendulum-v1 continuous-control performance
using the documented RL Baselines3 Zoo PPO configuration.

### Upstream sources

- RL Baselines3 Zoo v2.3.0.
- Revision: e06914e9835b8f3233b18d59943b1464b89ddb90.
- Stable-Baselines3 2.3.2.
- Gymnasium 0.29.1.
- Official Zoo hyperparameters: hyperparams/ppo.yml.
- Published reference: benchmark.md at the pinned revision.

### Reference result

- Requested training budget: 100000 transitions.
- Mean episode return: -172.225.
- Episode-level SD: 104.159.
- Evaluation episodes: 750.

The published result describes evaluation of one trained agent.
The episode SD does not represent independent training-seed variation.

### Training design

- Three independent training seeds: 101, 201, 301.
- Separated base seeds avoid overlap in the consecutive initial
  seed assignments of vectorised environments.
- Four training environments per model.
- Official Zoo hyperparameters unchanged.
- Requested training budget: 100000 transitions per model.
- CPU execution with two PyTorch threads.
- DummyVecEnv.
- No hyperparameter optimisation.
- Final-model evaluation; no best-checkpoint selection.

### Evaluation design

- 750 episodes per trained policy.
- Evaluation initial-condition seeds: 10000-10749.
- Same evaluation initial conditions for all policies.
- Random-action comparator with separate action RNG seeds:
  20000-20749.
- Deterministic PPO predictions.
- No policy updates during evaluation.
- Primary metric: undiscounted episode return.

### Analysis

Report individual training-seed means, episode-level SDs,
mean across training seeds and between-seed SD.

Compare each trained policy against the random-action baseline
under matched initial conditions.

Compare observed performance with the documented reference,
reporting discrepancies without retrospective tuning.

Training learning curves will be descriptive.

Three training seeds provide limited evidence concerning
training variability.

### Deviations from historical benchmark

The evaluation episode count matches the published reference.

The original benchmark uses a default evaluation seed of 0.
Our evaluation uses explicitly assigned per-episode seeds to
support controlled paired comparisons.

The historical model's exact training provenance and software
versions have not been established.

This is a reproduction of the documented configuration,
not an exact historical replication.

### Evidence

- configs/exp_r_pendulum.json
- scripts/train_pendulum.py
- scripts/evaluate_pendulum.py
- results/raw/EXP-R/
- results/checkpoints/EXP-R/

Results: [PENDING RUN: EXP-R].

## EXP-0: SimGlucose environment and glucose-control PPO pilot

### Objective

Establish a reproducible simulation environment and a competent learned glucose-control baseline before conducting the main intervention-allocation experiments.

### Simulator

- SimGlucose 0.2.11.
- Revision: `a6f6777586c860457a2a1e6cce6d0bd3fd33d1cc`.
- Inherited physiological model, sensor, pump and scenario generator.
- Project-specific Gymnasium adapter: `src/envs/simglucose_env.py`.
- Inherited implementations remain unmodified.

### Patient separation

Patient assignments are defined in `manifests/patient_splits.json`.

- Training: six adults.
- Validation: two adults.
- Held-out adult cohort: two adults.
- Held-out adolescent cohort: ten adolescents.
- Held-out child cohort: ten children.

Held-out cohorts must not be used for training, observation normalisation fitting, hyperparameter selection, checkpoint selection or gate calibration.

### Scenario separation

Permitted master episode seeds are defined in `manifests/scenario_splits.json`.

- Training: 100000–109999.
- Validation: 200000–200099.
- Test: 300000–300099.

Patient, sensor and scenario component seeds are deterministically derived from the master episode seed.

Development execution permits only training and validation partitions.

### Reference controller

Use the inherited SimGlucose `BBController` through `src/agents/reference_controller.py`.

The inherited algorithm and default controller configuration remain unchanged.

At each controller decision, the adapter receives:

- The most recent native CGM observation.
- Patient identity.
- Sampling interval.
- Meal rate returned by the preceding completed simulator interval.
- Previous reward and termination flag, as required by the inherited controller interface.

Meal information is zero immediately after reset. Future meal information is unavailable.

Call the inherited controller reset at the beginning of every episode.

The controller returns separate native basal and bolus components. Both are executed through the shared `GlucoseControlEnv.step_native()` interface.

The reference has privileged access to patient-specific parameters and previous meal information. Comparisons against learned controllers are therefore not equal-information comparisons.

Standalone and future gated reference execution must use identical controller configuration, input timing and native action execution.

### Remaining pilot design decisions

The final observation history, feature scaling, simulator action bounds, reward suitability, PPO training budget, checkpoint rule and pilot evaluation design remain to be established using development data only.

These settings must be recorded before the corresponding training runs.

Results: [PENDING RUN: EXP-0 PPO pilot].

### Learned observation representation

The glucose-control problem is treated as a partially observable Markov decision process. The learned controller receives a fixed history of observable signals rather than the simulator's latent physiological state.

The initial development representation uses 20 completed controller intervals, corresponding to 60 minutes at a three-minute sampling interval.

The observation is a 61-dimensional float32 vector containing:

1. 21 CGM measurements, including the current measurement.
2. 20 previously applied total insulin rates.
3. 20 binary indicators identifying valid historical intervals.

Features are ordered newest first within each group.

CGM measurements are divided by 100. Insulin rates are transformed using the natural logarithm of one plus the rate divided by a fixed numerical scale of 1 U/min.

No fitted observation normalisation is used.

At reset, the initial CGM is repeated to fill the glucose history. Previous-action history and validity indicators are zero-filled. Every completed transition adds the next CGM, actual applied insulin rate and a validity indicator of one. The oldest entries are discarded.

The history is updated through the shared native action-execution interface, including when the reference controller acts.

Patient identity, latent physiological state, diagnostic simulated BG, meal information and scenario seeds are excluded from the learned observation.

The inherited reference controller continues to receive the original native CGM and its explicitly permitted context.

The initial observation design remains subject to development-pilot assessment. Any revision must be documented before the main ensemble-training experiments and must not use held-out evaluation data.
### Learned action representation

The learned controller produces a scalar normalised continuous action z within [-1, 1].

A shared affine transformation maps the normalised action to a requested simulator rate:

u = u_min + (z + 1)(u_max − u_min)/2.

Physical bounds are specified explicitly in the environment configuration and validated against the inherited pump limits.

The learned action is represented as a native basal-only action before execution through the common `GlucoseControlEnv.step_native()` interface.

The inherited reference controller retains its separate basal and bolus components and bypasses the learned action transformation.

The affine mapping preserves ensemble averaging and proportionality between normalised action disagreement and requested physical action disagreement before inherited pump processing.

The actual applied insulin rate, after inherited pump processing, is recorded in the learned observation history.

The temporary development bounds of 0–30 U/min are retained solely for interface verification. Pilot-specific bounds and exploration parameters must be documented before PPO training.

No patient-specific scaling based on privileged physiological parameters is applied to learned actions.

### Episode-level evaluation metrics

All controllers are evaluated using the common `compute_episode_metrics()` implementation in `src/eval/metrics.py`.

Glucose outcomes use simulated BG recorded over completed sampling intervals. The initial reset measurement is excluded. Diagnostic BG is unavailable to learned policy inputs.

The primary episode-level outcome is observed time below range (TBR), defined as the percentage of recorded completed intervals with BG below 70 mg/dL.

Supporting glucose outcomes include:

- TBR below 54 mg/dL.
- TIR between 70 and 180 mg/dL inclusive.
- TAR above 180 mg/dL.
- TAR above 250 mg/dL.
- Mean, standard deviation and coefficient of variation of observed BG.

Additional outcomes include cumulative reward, applied insulin exposure, episode completion and physiological termination.

For an episode containing N completed intervals out of H planned intervals, observed glucose-range percentages use N as their denominator.

For each glucose-range category containing L observed intervals, full-horizon sensitivity bounds are calculated as:

Lower bound = 100 × L / H.

Upper bound = 100 × (L + H − N) / H.

These bounds describe extreme assumptions about missing intervals and do not constitute reconstructed trajectories or statistical confidence intervals.

Episode completion and termination status must accompany observed glucose-range metrics.

Total applied insulin exposure is calculated by summing applied simulator rates multiplied by their sampling interval.

For gated systems, realised deferral frequency is calculated as the percentage of executed eligible decisions selecting the reference controller. Reference selection and actual action change are recorded separately.

All decisions are initially assumed eligible for deferral. Any subsequent eligibility restrictions require explicit accounting.

Within-episode glucose standard deviation uses ddof=0. Ensemble action disagreement uses ddof=1.

Patient-level aggregation, paired comparisons, cohort weighting and statistical inference will be specified separately before held-out evaluation.

## EXP-1: Independent PPO ensemble training

### Training protocol freeze — 13 December 2026

### Objective

Train independent ensembles of PPO glucose-control policies for subsequent investigation of disagreement-guided reference-controller intervention allocation under virtual-population shift.

The learned-policy configuration is frozen following the completed EXP-0 development programme.

No further baseline hyperparameter, reward, observation-representation or algorithm selection is planned.

### Development outcome and protocol deviation

The original baseline competence criteria were not satisfied.

Development experiments demonstrated beneficial learning relative to initial and random policies on several metrics, but substantial residual hypoglycaemic exposure and heterogeneous patient-level performance remained.

The matched-seed observation comparison retained observation-v1 according to the predeclared selection rule.

Observation-v2 improved several representation-level mean metrics but failed the requirements for consistent TBR70 improvement across both matched seeds and absence of physiological validation terminations.

The study will proceed with the imperfect retained learned-policy configuration.

This is an explicit deviation from the original competence gate.

The rationale is that the primary research question concerns allocation of interventions using a fixed learned ensemble, rather than development of an optimal glucose controller.

The limitation must accompany interpretation of all subsequent results. Any benefit from deferral may depend on the weakness of the learned baseline and the strength and privileged information of the reference controller.

Module-leader confirmation of the deviation: [PENDING / record actual confirmation if obtained].

### Ensemble design

Five independent ensemble replicates will be trained.

Each ensemble contains five independently trained PPO members.

Total trained PPO policies: 25.

This increases the original proposed ensemble size from three to five members while retaining five independent ensemble replicates.

The increase is intended to reduce the dependence of the disagreement estimate on individual member predictions while retaining independent ensemble-level replication.

This is a computational and methodological design choice, not a formal power calculation.

All ensembles are disjoint in training-seed membership.

Training seeds are assigned deterministically from 1001 to 1025 and recorded in `manifests/ensemble_seeds.json`.

Previously trained development checkpoints will not be reused as main-study ensemble members.

The first member of each ensemble is predesignated as the single-policy comparator, system A.

### Patient and scenario separation

The existing patient and scenario manifests remain unchanged.

Training uses only the six previously assigned training adults.

Training episode master seeds are sampled from the existing training bank, 100000–109999.

The two validation adults and their separate scenario bank remain reserved for development evaluation and gate calibration.

Held-out adults, adolescents, children and test scenario seeds must not be used during main-study policy training, checkpoint selection, observation fitting or gate calibration.

No fitted observation normalisation is used.

### Frozen observation configuration

Observation-v1:

- 20 historical completed decisions.
- 61-dimensional float32 observation vector.
- 21 CGM measurements.
- 20 applied-action-history measurements.
- 20 validity-mask features.
- CGM divided by 100.
- Applied-action transformation: log(1 + u/1.0).
- No clock features.
- No patient identity, latent physiological state, diagnostic BG or future disturbance information.

### Frozen action configuration

The existing scalar normalised action representation and affine action mapping remain unchanged.

The learned simulator action range remains 0.0–0.1 U/min.

The reference retains its native basal and bolus interface and is not restricted to the learned action range.

These are simulation-interface settings, not clinical treatment recommendations.

### Frozen reward

Reward mode: `negative_risk_terminal`.

Risk scaling constant: 100.

Discount factor: 0.99.

The existing implemented and tested physiological termination correction remains unchanged.

All experimental controller conditions will use the same environment reward implementation.

### Frozen PPO configuration

Algorithm: Stable-Baselines3 PPO.

Policy: MlpPolicy.

Actor layers: [64, 64].

Critic layers: [64, 64].

Activation: Tanh.

Initial log action standard deviation: -1.0.

No additional actor-output bias initialisation.

Learning rate: 0.0003.

Rollout length: 2048.

Batch size: 64.

Optimisation epochs per rollout: 10.

Gamma: 0.99.

GAE lambda: 0.95.

Clip range: 0.2.

Entropy coefficient: 0.0.

Value-function coefficient: 0.5.

Maximum gradient norm: 0.5.

Execution device: CPU.

PyTorch threads per training process: 1.

The inherited PPO algorithm remains unmodified.

### Training budget and checkpoint selection

Requested training transitions per member: 250000.

Expected actual transitions per member: 251904, reflecting complete PPO rollout-buffer collection.

Expected total actual main-study transitions: 6297600.

All members receive the same training budget.

Every policy is trained independently from random initialisation.

Only the final checkpoint is selected for main-study evaluation.

Intermediate checkpoints are retained for reproducibility and descriptive training diagnostics but will not be selected using validation or test performance.

No poorly performing successfully completed member will be replaced on the basis of its evaluation outcomes.

Failed or interrupted training attempts will be retained. Retrying an incomplete attempt requires the same original member configuration and training seed.

### Experimental systems

A: Predesignated single PPO member.

B: Frozen ensemble mean without deferral.

C: Same ensemble with disagreement-guided reference selection.

D: Standalone privileged reference controller.

F: Same ensemble with independent random reference selection.

G: Same ensemble with observable-risk-guided reference selection.

Systems B, C, F and G reuse identical learned-policy checkpoints within each ensemble replicate.

System A reuses the predesignated first member and therefore has a smaller total learned-policy training budget than the ensemble.

A versus B is not a compute-matched comparison.

### Frozen gate score definitions

Disagreement score: sample standard deviation of bounded deterministic normalised member actions, with ddof=1.

Observable-risk score: negative current observable CGM, calculated as -100 times observation index zero.

Threshold gates use a strict greater-than comparison.

Random deferral uses an independent Bernoulli decision generator with separately assigned reproducible seeds.

The reference proposal is calculated at every gated decision, whether selected or not.

Reference selection and effective applied-action change are recorded separately.

The effective action-change comparison uses an absolute floating-point tolerance of 1e-12 in simulator action-rate units.

The disagreement score is an action-variation statistic, not a calibrated epistemic uncertainty measure or a safety guarantee.

### Configuration and reproducibility

Frozen training specification:

`configs/exp_1_ensemble_training.json`

Frozen resolved environment:

`configs/exp_1_environment.json`

Independent ensemble assignments:

`manifests/ensemble_seeds.json`

Individual training configurations:

`configs/exp_1_members/`

Training orchestration and verification:

`scripts/train_ensemble.py`

The initial execution configuration uses two concurrent CPU training processes, subject to available memory.

Worker count is a computational execution parameter rather than a learning hyperparameter.

Each completed run must retain its configuration, provenance, checkpoint, training monitor, summary and completion status.

The final checkpoint index will record the exact accepted run directories and checkpoint hashes.

### Subsequent protocol requirements

This entry freezes the main learned-policy training design.

Validation threshold calibration, random comparator operating points, intervention-rate matching, final held-out evaluation design and statistical analysis must be specified separately before the corresponding experimental stages.

The planned primary contrast is disagreement-guided versus random intervention allocation at comparable realised intervention rates, with ungated ensemble comparison providing supporting evidence.

No held-out threshold selection or outcome-based checkpoint selection is permitted.

No held-out execution is permitted until the evaluation and analysis protocol is frozen.

EXP-1 results: [PENDING RUN: EXP-1].

All experiments are restricted to virtual-patient simulation.

## EXP-2B: Validation-only closed-loop gate calibration

### Objective

Estimate realised reference-selection rates under closed-loop execution and identify comparable validation-derived operating points for disagreement-guided, random and observable-risk-guided deferral.

All EXP-1 checkpoints remain frozen.

### Validation population

Use all five independent ensembles, adult#004 and adult#005, and scenario master seeds 200000–200009.

Gymnasium seed: 42.

Full 1440-minute simulation horizon.

### Candidate grid

Retain the original EXP-2A disagreement and observable-risk thresholds corresponding to nominal targets of 5%, 10% and 20%.

Evaluate identical threshold values only once within each ensemble and gate type.

Where an observable-risk threshold equals the maximum observed score and produces zero ungated exceedance, add one threshold equal to the next representable floating-point value below the observed maximum.

This is a prespecified refinement introduced following inspection of EXP-2A calibration score distributions and before EXP-2B closed-loop execution.

The existing strict greater-than comparison remains unchanged.

Random-deferral candidate probabilities: 0.05, 0.10 and 0.20.

Random gate seeds are assigned reproducibly from a separate base seed of 9101, ensemble identity, patient index, scenario master seed and a calibration-specific namespace.

The same random stream is used across probability candidates within each matched episode.

### Realised-rate aggregation

For each candidate, calculate the deferral fraction using completed eligible decision steps.

Aggregate episode-level rates with equal scenario and patient weighting.

Record effective action-change rates separately.

Report physiological terminations, episode completion and missing-horizon sensitivity bounds alongside observed glucose outcomes.

### Operating-point selection

For each ensemble and nominal target, select the disagreement candidate with realised validation deferral rate closest to the nominal target.

Select the random and observable-risk candidates with realised validation deferral rates closest to that selected disagreement candidate's realised rate.

For equal absolute rate discrepancies, prefer the lower realised rate. Resolve remaining ties deterministically by candidate identity.

Glucose outcomes, cumulative reward and physiological performance must not enter the operating-point selection rule.

The primary nominal target remains 10%.

An absolute difference of no more than 2 percentage points is used as an engineering feasibility criterion for validation target attainment and comparator rate matching.

This tolerance does not establish statistical equivalence.

Where the finite candidate grid cannot achieve the tolerance, report the mismatch explicitly. Do not retrospectively modify the grid using glucose outcomes.

### Interpretation and held-out separation

Validation-calibrated operating points do not guarantee equal realised intervention rates under population shift.

Fixed selected thresholds and probabilities must be retained during held-out evaluation.

Any remaining held-out rate mismatch must be reported.

Secondary common-support rate comparisons will be descriptive and must not involve outcome-based threshold selection or extrapolation beyond observed intervention-rate support.

The exact held-out sweep and statistical analysis will be frozen separately before held-out execution.

### Reproducibility

Configuration:

`configs/exp_2b_gate_calibration.json`

Implementation:

`scripts/calibrate_gates.py`

Tests:

`tests/test_gate_calibration.py`

Pinned score-collection source:

`results/raw/EXP-2/score_collection/20261214T133831811935Z/`

The calibration implementation will retain exact source hashes, candidate parameters, per-episode metrics, step-level diagnostics, candidate summaries and selected operating points.

EXP-2B results: [PENDING RUN].

No held-out data may be accessed during calibration.
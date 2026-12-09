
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
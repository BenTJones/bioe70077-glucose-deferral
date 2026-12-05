
# Research Log

**Module:** BIOE70077 — Reinforcement Learning for Bioengineers  
**Institution:** Imperial College London  
**Project:** Does Policy Disagreement Improve Intervention Allocation Under
Population Shift? A Virtual-Patient Study of RL for Glucose Control.

**Status:** Development and baseline reproduction.

## Record conventions

- [PENDING]: task, decision or result not yet completed.
- [VERIFY]: claim or assumption requiring verification.
- Experimental results must be traceable to saved raw outputs.
- Development diagnostics are distinguished from scientific experiments.
- Failed runs, negative results and methodological deviations are retained.
- Git history records revisions to this document.
- All experiments concern virtual patients only. No clinical validation
  or real-world treatment recommendations are implied.

---

## Experiment Register

| ID | Experiment | Status |
|---|---|---|
| EXP-R | Zoo Pendulum PPO benchmark reproduction | Preparation |
| EXP-0 | Simulator verification and glucose-control PPO pilot | In progress |
| EXP-1 | Independent PPO ensemble training | Pending |
| EXP-2 | Adult validation and threshold calibration | Pending |
| EXP-3 | Held-out adult and shifted population evaluation | Pending |
| EXP-4 | Matched-rate deferral comparison | Pending |
| EXP-5 | Disagreement and failure-mechanism analysis | Pending |
| EXP-6 | Robustness and sensitivity analysis | Pending |

---

## LOG-0001 | 2026-11-30 | Repository and Environment Setup

**Experiment:** EXP-0.

**Objective:** Establish an isolated, reproducible software environment
and auditable project repository.

### Repository

- Repository: `bioe70077-glucose-deferral`.
- Initial commit: `349ad53`.
- Branch: `main`.
- Initial push to `origin/main` succeeded.
- Upstream implementations are installed as dependencies and remain
  unmodified.
- Project-specific code is maintained separately under `src/`.
- Virtual environments, scratch files, large checkpoints and the
  coursework paper are excluded from Git.

### Initial installation failure

Python 3.11 was initially unavailable on the machine.

An initial installation using Python 3.12.7 successfully installed
SimGlucose, but importing the package failed:

    ModuleNotFoundError: No module named 'distutils'

The inherited Gym 0.9.4 dependency imports distutils, which was removed
from the Python standard library in Python 3.12.

### Resolution

- Installed Python 3.11.9.
- Recreated the project virtual environment at `.venv`.
- Pre-pinned NumPy 1.26.4 and pandas 2.2.3 as compatibility precautions.
- Installed SimGlucose directly from a recorded upstream Git commit.
- Simulator import and dependency checks subsequently passed.

The NumPy and pandas constraints were precautionary. Compatibility
without these constraints was not tested.

### Verified simulator environment

| Component | Version |
|---|---|
| Python | 3.11.9 |
| pip | 26.3 |
| setuptools | 65.5.0 |
| SimGlucose | 0.2.11 |
| Gym | 0.9.4 |
| Gymnasium | 0.29.1 |
| NumPy | 1.26.4 |
| pandas | 2.2.3 |
| SciPy | 1.17.1 |
| matplotlib | 3.11.2 |

**SimGlucose upstream revision:**

`a6f6777586c860457a2a1e6cce6d0bd3fd33d1cc`

No upstream Git tags were returned by the tag lookup on 2026-11-30.

### Dependency verification

`python -m pip check`

Result:

    No broken requirements found.

### Evidence

- `requirements-lock.txt` (initial simulator-only version).
- `requirements-simglucose-lock.txt` (preserved simulator snapshot).
- `scripts/audit_simglucose.py`.
- `results/raw/EXP-0/audit/audit_2026-11-30.txt`.
- Initial Git commit `349ad53`.

### Status

Environment installation and basic import verification passed.

---

## LOG-0002 | 2026-11-30 | Simulator API and Licence Audit

**Experiment:** EXP-0.

**Objective:** Establish the available virtual population, inherited
software interfaces, controller behaviour and licensing constraints.

### Virtual patient inventory

Verified against the installed `vpatient_params.csv`.

| Cohort | Patient IDs | Count |
|---|---|---:|
| Adults | adult#001–adult#010 | 10 |
| Adolescents | adolescent#001–adolescent#010 | 10 |
| Children | child#001–child#010 | 10 |
| Total | | 30 |

Installed parameter files:

- `Quest.csv`
- `pump_params.csv`
- `sensor_params.csv`
- `vpatient_params.csv`

No Gymnasium environment IDs containing `simglucose` were registered
at the time of inspection.

### API audit

Script: `scripts/audit_simglucose_api.py`.

Selected inherited source files were copied into
`scratch/upstream_src/` for inspection. Installed upstream files
were not modified.

The Gymnasium environment class is named:

    T1DSimGymnaisumEnv

The spelling is inherited from upstream.

Constructor:

    __init__(
        patient_name=None,
        custom_scenario=None,
        reward_fun=None,
        seed=None,
        render_mode=None
    )

Reset:

    reset(seed=None, options=None)

Step:

    step(action)

### Inherited environment behaviour

- The Gymnasium wrapper exposes a scalar basal-only action.
- The underlying simulator accepts separate basal and bolus components.
- The Gymnasium wrapper returns a single CGM observation.
- The reset seed is not explicitly propagated to the underlying legacy
  simulator by the Gymnasium reset method.
- Constructor seeding and fresh environment instances are therefore
  used for initial deterministic replay tests.
- The Gymnasium wrapper returns `truncated=False`; an external episode
  horizon must be imposed.

### Reference controller audit

The inherited `BBController`:

- Produces separate basal and bolus actions.
- Uses current CGM, meal information, sampling interval and patient
  identity.
- Uses patient-specific parameters where available.
- Falls back to average parameters when a matching patient is absent.

The controller has access to information not necessarily available to
the learned PPO policies. It is therefore classified as a privileged
reference controller.

### Licence audit

Upstream LICENSE files were retrieved on 2026-11-30.

| Component | Licence | Copyright holder |
|---|---|---|
| SimGlucose | MIT | Jinyu Xie, 2017 |
| Stable-Baselines3 | MIT | Antonin Raffin, 2019 |
| RL Baselines3 Zoo | MIT | Antonin Raffin, 2019 |
| Gymnasium | MIT | OpenAI, 2016; Farama Foundation, 2022 |

### Audited upstream revisions

| Component | Revision |
|---|---|
| SimGlucose | `a6f6777586c860457a2a1e6cce6d0bd3fd33d1cc` |
| Stable-Baselines3 | `95a40163c78037363c0390263869236a85814dc8` |
| RL Baselines3 Zoo | `d802099afb5ad62f75a0336e922416316162c07c` |
| Gymnasium | `69eae3b0f292bf3f2f4da7771c52c82ed5a5c8cd` |

The SB3, Zoo and Gymnasium revisions above are audited repository
HEADs, not necessarily the revisions corresponding to the installed
experimental package versions.

### Evidence

- `scripts/audit_simglucose.py`.
- `scripts/audit_simglucose_api.py`.
- `licences/simglucose_LICENSE.txt`.
- `licences/sb3_LICENSE.txt`.
- `licences/zoo_LICENSE.txt`.
- `licences/gymnasium_LICENSE.txt`.
- `NOTICE_third_party.md`.

### Outstanding

- Separate provenance and licensing terms of patient parameter CSVs:
  [PENDING].
- Licence evidence corresponding to final experimental dependency
  versions: [PENDING].
- Independent redistribution of parameter CSVs is avoided until
  their terms are established.

---

## LOG-0003 | 2026-12-04 | Simulator Interaction and Action Interface

**Experiment:** EXP-0.

**Objective:** Verify environment construction, reset and transition
execution, and establish the requirements for a shared controller
interface.

### Diagnostic configuration

- Patient: `adult#001`.
- Constructor seed: 42.
- Reset seed argument: 42.
- Policy: fixed zero-action diagnostic.

### Observed results

| Item | Value |
|---|---|
| Observation space | `Box(0.0, 1000.0, (1,), float32)` |
| Action space | `Box(0.0, 30.0, (1,), float32)` |
| Sampling interval | 3 minutes |
| Initial CGM | 124.65735 mg/dL |
| Initial simulated BG | 139.863126 mg/dL |
| Initial simulated time | 2018-01-01 13:00 |
| First-step CGM | 124.59329 mg/dL |
| First-step simulated BG | 139.701275 mg/dL |
| First-step reward | 0.023102783 |
| First-step terminated | False |
| First-step truncated | False |

Environment construction, reset and one simulation step completed
without errors.

### Source audit

Inspected:

- `simglucose/simulation/env.py`
- `simglucose/actuator/pump.py`

Findings:

1. Basal and bolus actions undergo separate pump quantisation and
   clipping before being summed.

2. Summing the BBController outputs and submitting them through
   the basal-only interface cannot be assumed equivalent to native
   basal-bolus execution.

3. The simulator advances internally in smaller increments and
   returns interval-averaged BG and CGM values.

4. Termination occurs when interval-averaged simulated BG is below
   10 mg/dL or above 600 mg/dL.

5. The inherited default reward is the difference between consecutive
   CGM-derived glucose-risk values.

6. Additional diagnostic information includes simulated BG, meal
   disturbance, patient identity and latent physiological state.

7. The upstream history export potentially misaligns action and
   meal histories with observation timestamps because the observation
   histories include an initial sample.

### Methodological implications

- Learned policies must not receive latent simulator state or simulated
  BG through the diagnostic information dictionary.
- Controller actions and resulting observations must be logged with
  explicit temporal alignment.
- Terminated episodes must be retained in evaluation.
- A common action execution interface is required before comparing
  gated and standalone reference controllers.
- The timing and availability of meal information for the reference
  controller require further inspection.

### Status

First simulator transition passed.

Common action execution interface and fallback equivalence:
[PENDING].

---

## LOG-0004 | 2026-12-04 | Deterministic Simulator Smoke Test

**Experiment:** EXP-0.

**Objective:** Verify full episode execution, deterministic trajectory
replay and initial simulator-only throughput.

### Configuration

| Item | Value |
|---|---|
| Script | `scripts/smoke_simglucose.py` |
| Config | `configs/smoke_simglucose.json` |
| Patient | adult#001 |
| Constructor seed | 42 |
| Policy | Fixed zero action |
| Planned horizon | 1440 minutes |
| Sampling interval | 3 minutes |
| Maximum decision steps | 480 |
| Repeats | 2 fresh environment instances |

Command:

    python scripts\smoke_simglucose.py --config configs\smoke_simglucose.json

The repeated executions use identical configurations and action
sequences. They are engineering reproducibility checks, not independent
statistical replicates.

### Results

| Metric | Value |
|---|---:|
| Completed decision steps | 480 |
| Simulated duration | 1440 minutes |
| Terminated | False |
| Truncated | False |
| Horizon reached | True |
| Runtime, rollout 1 | 4.3681062 s |
| Runtime, rollout 2 | 4.6022940 s |
| Mean episode runtime | 4.4852 s |
| First-rollout throughput | 109.8874 steps/s |
| Deterministic replay check | True |

### Raw evidence

`results/raw/EXP-0/smoke/20261204T223440400267Z/`

Saved configuration, individual rollout CSVs and summary JSON.

### Interpretation

- A complete 24-hour simulated episode executed successfully.
- Identical recorded trajectories demonstrate deterministic replay
  for this patient, seed, fixed action sequence and software environment.
- The measured throughput provides an initial simulator-only compute
  estimate.
- Successful episode completion does not establish effective glucose
  regulation.
- No PPO training or clinical validation was performed.

### Limitations

- Only one patient, seed and action sequence were tested.
- Identical exogenous disturbances across different action sequences
  remain unverified.
- Reference-controller execution remains untested.
- Actual glucose-control PPO training throughput is unknown.
- Exact execution commit and script hash: [PENDING].

### Status

Simulator smoke-test milestone passed.

EXP-0 remains open pending the multi-patient adapter, fallback tests
and glucose-control PPO pilot.

---

## LOG-0005 | 2026-12-05 | Hardware and Dependency Compatibility

**Experiment:** EXP-R preparation.

**Objective:** Establish the available computational resources and
identify a compatible reinforcement learning software stack without
breaking the verified simulator environment.

### Hardware

| Item | Value |
|---|---|
| CPU | 13th Gen Intel Core i7-13700H |
| Logical processors | 20 |
| Physical memory | 16,109 MB |
| Operating system | Windows |
| Python platform string | Windows-10-10.0.26200-SP0 |
| NVIDIA management utility | `nvidia-smi` unavailable |
| Selected training device | CPU |

NVIDIA GPU availability was not established by the hardware audit.
The project will initially use CPU execution.

### Dependency compatibility

Preserved the original simulator requirements in:

`requirements-simglucose-lock.txt`

Executed:

    python -m pip check

Result:

    No broken requirements found.

Executed:

    python -m pip install --dry-run -c requirements-simglucose-lock.txt stable-baselines3==2.3.2

Dependency resolution succeeded with the existing Gymnasium 0.29.1,
NumPy 1.26.4 and pandas 2.2.3 installations.

The unconstrained dependency resolver proposed:

- PyTorch 2.15.0.
- setuptools 84.2.1.

No packages were installed during the dry-run.

### Decision

Select SB3 2.3.2 and PyTorch 2.3.1 CPU for the initial experimental
environment.

Rationale:

- Preserve Gymnasium 0.29.1 compatibility.
- Avoid unnecessary changes to the verified simulator dependencies.
- Retain setuptools functionality required by the inherited simulator.
- Reduce unnecessary version differences when using an older PPO
  implementation.

These are compatibility-oriented choices. They do not establish that
the original Zoo benchmark used these exact versions.

---

## LOG-0006 | 2026-12-05 | RL Software Installation

**Experiment:** EXP-R preparation.

**Objective:** Install and verify the numerical and reinforcement
learning libraries required for PPO training.

### Dependency constraints

Confirmed installed setuptools version: 65.5.0.

Created `constraints-rl.txt` from the simulator dependency lock and
added the existing setuptools version as an explicit constraint.

Commands:

    copy requirements-simglucose-lock.txt constraints-rl.txt

    python -c "import importlib.metadata as m; print('setuptools==' + m.version('setuptools'))" >> constraints-rl.txt

### PyTorch installation

Command:

    python -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu -c constraints-rl.txt

Installation succeeded.

### Numerical diagnostic

Executed a simple PyTorch tensor-squaring operation.

Observed:

    Torch: 2.3.1+cpu
    CUDA available: False
    Threads: 14
    tensor([1., 4., 9.])

The tensor calculation returned the expected result.

CUDA unavailability refers to the installed CPU-only PyTorch build
and does not establish physical GPU absence.

The reported thread count is PyTorch's observed default at the time
of the diagnostic, not a frozen experimental thread setting.

### Stable-Baselines3 installation

Command:

    python -m pip install stable-baselines3==2.3.2 -c constraints-rl.txt

Installation succeeded.

### Post-installation verification

| Component | Verified version |
|---|---|
| Stable-Baselines3 | 2.3.2 |
| PyTorch | 2.3.1+cpu |
| Gymnasium | 0.29.1 |
| NumPy | 1.26.4 |
| pandas | 2.2.3 |
| matplotlib | 3.11.2 |
| setuptools constraint | 65.5.0 |

Additional installed numerical dependencies include:

| Component | Version |
|---|---|
| Intel MKL | 2021.4.0 |
| Intel OpenMP | 2021.4.0 |
| TBB | 2021.13.1 |
| SymPy | 1.14.0 |

Dependency check:

    No broken requirements found.

Imports of SB3, PyTorch, Gymnasium and SimGlucose all passed.

### Status

RL software installation and basic runtime checks passed.

Full dependency lock exported using:

    python -m pip freeze --all > requirements-lock.txt

Post-export dependency check passed with no broken requirements.

The original simulator-only dependency snapshot is retained in
`requirements-simglucose-lock.txt`.

## LOG-0007 | 2026-12-05 | Simulator Regression Test

**Experiment:** EXP-0.

**Objective:** Verify that installation of PyTorch and SB3 did not
prevent previously working simulator functionality.

### Configuration

Repeated the simulator smoke test using the same configuration as
LOG-0004.

- Patient: adult#001.
- Constructor seed: 42.
- Fixed zero-action policy.
- Horizon: 1440 simulated minutes.
- Two fresh environment instances.

Command:

    python scripts\smoke_simglucose.py --config configs\smoke_simglucose.json

### Results

| Metric | Original | Post-installation |
|---|---:|---:|
| Completed steps | 480 | 480 |
| Simulated duration (min) | 1440 | 1440 |
| Terminated | False | False |
| Truncated | False | False |
| Horizon reached | True | True |
| Rollout 1 runtime (s) | 4.3681062 | 5.7513234 |
| Rollout 2 runtime (s) | 4.6022940 | 5.5354823 |
| Mean runtime (s) | 4.4852 | 5.6434 |
| First-rollout throughput (steps/s) | 109.8874 | 83.4591 |
| Within-run deterministic replay | True | True |

### Raw evidence

Original:

`results/raw/EXP-0/smoke/20261204T223440400267Z/`

Post-installation:

`results/raw/EXP-0/smoke/20261205T004703411546Z/`

### Interpretation

- Full episode execution remains functional after the RL dependency
  installation.
- Deterministic replay passed within both software configurations.
- The post-installation execution was slower than the original
  execution.
- The runtime difference cannot be attributed to SB3 or PyTorch
  installation alone because system load and other execution
  conditions were not controlled.

### Cross-environment trajectory verification

Compared the original and post-installation `rollout1.csv` files
using pandas DataFrame.equals().

| Metric | Result |
|---|---|
| Identical recorded trajectories | True |
| Original dimensions | (480, 13) |
| Post-installation dimensions | (480, 13) |

The recorded trajectory was unchanged after installation of
PyTorch and Stable-Baselines3 for the tested patient, seed and
fixed action sequence.

This does not establish equivalence for all possible simulator
configurations or policies.

### Status

Functional regression and cross-environment trajectory
equivalence checks passed.

## LOG-0008 | 2026-12-05 | First PPO Training Diagnostic

**Experiment:** EXP-R preparation.

**Objective:** Verify that the installed RL stack can instantiate
a PPO actor-critic model, collect environment transitions and perform
optimisation updates.

This is an engineering diagnostic, not the formal Zoo benchmark
reproduction.

### Configuration

| Item | Value |
|---|---|
| Environment | Pendulum-v1 |
| Algorithm | PPO |
| Implementation | Stable-Baselines3 2.3.2 |
| Policy | MlpPolicy |
| Device | CPU |
| Seed | 42 |
| Environment instances | 1 |
| Rollout length (`n_steps`) | 256 |
| Minibatch size | 64 |
| Requested training steps | 1024 |
| Learning rate | 0.0003 |
| PPO clip range | 0.2 |

Other PPO parameters were inherited from the installed SB3 defaults.

### Execution

    python -c "import gymnasium as gym; from stable_baselines3 import PPO; env=gym.make('Pendulum-v1'); model=PPO('MlpPolicy', env, n_steps=256, batch_size=64, seed=42, device='cpu', verbose=1); model.learn(total_timesteps=1024); print('PPO training diagnostic passed'); env.close()"

SB3 automatically wrapped the environment with:

- `Monitor`.
- `DummyVecEnv`.

### Training output

Values below are recorded at the precision displayed by the terminal.

| Iteration | Total steps | Mean episode return | Reported FPS |
|---:|---:|---:|---:|
| 1 | 256 | -1190 | 2361 |
| 2 | 512 | -1270 | 1209 |
| 3 | 768 | -1280 | 1039 |
| 4 | 1024 | -1260 | 949 |

Mean episode length was 200 at all four reporting iterations.

### Final displayed optimisation diagnostics

| Metric | Value |
|---|---:|
| Approximate KL divergence | 0.0013233717 |
| Clip fraction | 0 |
| Clip range | 0.2 |
| Entropy loss | -1.4 |
| Explained variance | 0.0352 |
| Learning rate | 0.0003 |
| Loss | 3.83e+03 |
| Logged `n_updates` | 30 |
| Policy gradient loss | -0.00118 |
| Policy standard deviation | 0.986 |
| Value loss | 7.5e+03 |

The final displayed optimisation metrics describe the training
statistics available at the fourth rollout logging point. They are
not necessarily statistics from the final optimisation phase after
that rollout.

### Completion

Observed terminal message:

    PPO training diagnostic passed

The requested 1024 environment steps were reached without a runtime
error.

### Interpretation

- SB3 successfully initialised the PPO model.
- Environment interaction, rollout collection and optimisation
  executed successfully.
- Training statistics were produced without an observed numerical
  exception.
- The diagnostic establishes basic PPO runtime functionality.
- Episode returns did not show clear improvement over this short
  training run.
- No independent evaluation or random-policy comparison was performed.
- The diagnostic therefore does not establish successful learning,
  convergence or reproduction of the published benchmark.
- Pendulum throughput cannot be treated as glucose-control PPO
  throughput because the environments have different computational
  costs.

### Limitations

- One training seed.
- Small diagnostic interaction budget.
- Non-Zoo diagnostic hyperparameters.
- No saved model checkpoint.
- No independent evaluation seed bank.
- No scripted formal experiment configuration.
- Terminal output supplied; repository archival of raw output:
  [PENDING].

### Status

PPO software diagnostic passed.

Formal EXP-R benchmark reproduction remains [PENDING].

### Zoo dependency conflict and resolution

The initial constrained Zoo installation failed with
`ResolutionImpossible`.

**Cause**
- Existing constraint: python-dateutil==4.0.0.
- Transitive dependency typepy[datetime] requires
  python-dateutil >=2.8.0,<3.0.0.
- No version satisfies both requirements.

**Resolution**
- Changed the python-dateutil constraint in
  `constraints-zoo.txt` to 2.9.0.post0.
- Zoo installation subsequently succeeded.
- Post-installation dependency check passed.

**Verified runtime versions**

| Component | Version |
|---|---|
| RL Baselines3 Zoo | 2.3.0 |
| Stable-Baselines3 | 2.3.2 |
| python-dateutil | 2.9.0.post0 |

Imports of Zoo, SB3 and SimGlucose passed.

The targeted dependency downgrade was necessary to satisfy
Zoo's transitive dependency requirements.

### Post-Zoo simulator regression test

**Experiment:** EXP-0.

Repeated the existing smoke-test configuration following Zoo
installation and the python-dateutil downgrade.

| Metric | Result |
|---|---|
| Patient | adult#001 |
| Seed | 42 |
| Completed steps | 480 |
| Simulated duration | 1440 minutes |
| Terminated | False |
| Truncated | False |
| Horizon reached | True |
| Rollout 1 runtime | 5.1870900 s |
| Rollout 2 runtime | 5.2113812 s |
| Mean runtime | 5.1992 s |
| First-rollout throughput | 92.5374 steps/s |
| Deterministic replay | True |

**Raw evidence:**

`results/raw/EXP-0/smoke/20261205T012149331405Z/`

**Interpretation**
- Simulator execution remains functional following Zoo installation.
- Both same-seed rollouts completed the planned 24-hour horizon.
- Within-run deterministic replay passed.
- Runtime differences between installation stages cannot be
  causally attributed to dependency changes because computational
  conditions were not controlled.

### Final trajectory and dependency verification

Compared the original and post-Zoo simulator trajectories using
pandas DataFrame.equals().

| Metric | Result |
|---|---|
| Identical recorded trajectories | True |
| Original dimensions | (480, 13) |
| Post-Zoo dimensions | (480, 13) |

The Zoo installation and python-dateutil downgrade did not alter
the recorded simulator trajectory for the tested patient, seed
and fixed action sequence.

### Final dependency lock

Exported the complete experimental environment using:

    python -m pip freeze --all > requirements-lock.txt

Post-installation dependency check:

    No broken requirements found.

Verified final package versions:

- Gymnasium 0.29.1
- Stable-Baselines3 2.3.2
- RL Baselines3 Zoo 2.3.0
- SB3-Contrib 2.3.0
- PyTorch 2.3.1+cpu
- setuptools 65.5.0
- python-dateutil 2.9.0.post0

Pinned upstream revisions:

- SimGlucose: a6f6777586c860457a2a1e6cce6d0bd3fd33d1cc
- RL Baselines3 Zoo: e06914e9835b8f3233b18d59943b1464b89ddb90

The pre-Zoo dependency snapshot is retained in
`requirements-pre-zoo-lock.txt`.

**Status:** dependency installation, runtime verification,
functional regression and cross-environment trajectory
equivalence checks passed.

EXP-0 simulator installation milestone complete.
EXP-0 remains open for controller development and PPO pilot.

Formal EXP-R training remains pending.

**Status:** Zoo installation and basic runtime verification passed.


## LOG-0010 | 2026-12-05 | EXP-R: PPO Benchmark Reproduction

**Experiment:** EXP-R.

**Status:** Training and evaluation complete.
Final evidence archival and figure generation pending.

### Objective

Reproduce the documented RL Baselines3 Zoo PPO performance
on Pendulum-v1 and establish a working continuous-control
baseline before extending PPO to SimGlucose.

### Inherited implementation

- Stable-Baselines3 2.3.2.
- RL Baselines3 Zoo 2.3.0.
- Gymnasium 0.29.1.
- PyTorch 2.3.1+cpu.
- Zoo revision: `e06914e9835b8f3233b18d59943b1464b89ddb90`.
- Official Pendulum-v1 PPO hyperparameters retained.
- Upstream PPO and Zoo implementations unmodified.

### Project implementation

- `configs/exp_r_pendulum.json`
- `scripts/train_pendulum.py`
- `scripts/evaluate_pendulum.py`
- `protocol.md`

The project-specific scripts orchestrate independent training,
record experiment metadata, verify model integrity and perform
controlled evaluation.

### Experimental design

| Parameter | Setting |
|---|---|
| Environment | Pendulum-v1 |
| Training seeds | 101, 201, 301 |
| Independent training runs | 3 |
| Requested training steps per model | 100000 |
| Training environments per model | 4 |
| Rollout length per environment | 1024 |
| Device | CPU |
| PyTorch threads | 2 |
| Hyperparameter optimisation | None |
| Model selection | Final trained model |
| Evaluation episodes per policy | 750 |
| Evaluation steps per policy | 150000 |
| Evaluation initial-condition seeds | 10000-10749 |
| Random-policy action seeds | 20000-20749 |
| PPO evaluation | Deterministic |
| Comparator | Uniform random actions |
| Primary metric | Undiscounted episode return |

Evaluation initial conditions were matched across all policies.
Evaluation seeds were separate from training seed assignments.

### Training results

All three independent training runs were reported as completed.

Each PPO rollout contained 4096 transitions. Completing 25
rollout buffers results in 102400 actual training transitions.

| Metric | Seed 101 | Seed 201 | Seed 301 |
|---|---:|---:|---:|
| Actual training steps | [VERIFY] | 102400 | 102400 |
| Final logged training return | [VERIFY] | -193 | -182 |
| Final logged explained variance | [VERIFY] | 0.999 | 1.000 |
| Final logged value loss | [VERIFY] | 0.156 | 0.068 |
| Final logged FPS | [VERIFY] | 1298 | 1384 |
| Reported elapsed time (s) | [VERIFY] | 78 | 73 |

Training returns improved substantially during the observed runs.

These are rounded training statistics, not independent evaluation
results. Exact training runtimes and model metadata are recorded
in the seed-specific training summaries.

### Evaluation debugging

The initial evaluation attempt completed random-policy rollout
collection but failed during summary calculation.

Error:

    KeyError: 'episode_returns'

Cause: inconsistent DataFrame column naming.

A second implementation error was identified during inspection:
the PPO prediction keyword `determinstic` was misspelled.

Corrections:
- Changed `episode_returns` to `episode_return`.
- Changed `determinstic` to `deterministic`.
- Re-evaluated the trained models without retraining.

These corrections did not alter the intended experimental
configuration, training budget or evaluation seed bank.

Failed evaluation evidence retained: [VERIFY archive path].
Evaluator correction commit: [VERIFY].

### Final evaluation results

| Policy | Mean return | Episode SD | Episodes |
|---|---:|---:|---:|
| Published Zoo reference | -172.225 | 104.159 | 750 |
| Random baseline | -1221.496 | 280.766 | 750 |
| PPO seed 101 | -172.982 | 113.164 | 750 |
| PPO seed 201 | -184.393 | 141.093 | 750 |
| PPO seed 301 | -172.675 | 109.537 | 750 |

All evaluated policies completed 150000 evaluation transitions
across 750 episodes.

Total evaluation budget:
- PPO evaluation episodes: 2250.
- Random evaluation episodes: 750.
- Total evaluation episodes: 3000.
- Total evaluation transitions: 600000.

### Evaluation runtime

| Policy | Runtime (s) |
|---|---:|
| Random baseline | 5.7013 |
| PPO seed 101 | 28.2663 |
| PPO seed 201 | 28.8589 |
| PPO seed 301 | 29.3225 |

### Aggregate results

| Metric | Value |
|---|---:|
| Independent PPO training runs | 3 |
| Mean return across training seeds | -176.683517 |
| Between-training-seed sample SD | 6.678204 |
| Published reference mean | -172.225 |
| Published reference episode SD | 104.159 |
| Signed difference from reference | -4.458517 |
| Absolute difference from reference | 4.458517 |
| Relative reference cost discrepancy | 2.59% |
| Mean return improvement over random | 1044.812271 |
| Mean episode cost reduction vs random | 85.54% |

### Paired comparison against random actions

| PPO training seed | Mean return improvement |
|---|---:|
| 101 | 1048.514 |
| 201 | 1037.103 |
| 301 | 1048.820 |

Positive differences indicate improved performance relative
to random actions under matched initial conditions.

### Statistical methodology

Episode-level standard deviations were calculated using
NumPy std with ddof=0, matching the Zoo benchmark procedure.

The between-training-seed standard deviation was calculated
using ddof=1 across the three independent policy means.

The 2250 PPO evaluation episodes are not 2250 independent
training replicates. There are three independent trained
policies evaluated using a shared initial-condition seed bank.

### Interpretation

All three independently trained PPO policies substantially
outperformed the random-action baseline.

The mean reproduced return was -176.684, compared with
the documented Zoo reference of -172.225.

The absolute discrepancy was 4.459 return units, corresponding
to approximately 2.59% of the reference magnitude.

The observed results support a successful descriptive
reproduction of the documented PPO configuration.

This establishes an effective continuous-control PPO baseline
and supports subsequent application to SimGlucose.

### Limitations

- Only three independent training seeds were used.
- The published reference describes one trained model.
- Published episode-level SD cannot be directly compared with
  our between-training-seed SD.
- Historical training-model provenance and exact original
  dependency versions remain incompletely established.
- The evaluation seed protocol differs from the original
  Zoo benchmark.
- No formal statistical equivalence margin was predefined.
- Agreement with the reference is therefore descriptive,
  not proof of statistical equivalence.
- Pendulum performance does not establish effective glucose
  control or physiological safety.
- No original glucose-control contribution has yet been
  evaluated.

### Raw evidence

Run ID: `20261205T173151765392Z`.

Training and evaluation evidence:

`results/raw/EXP-R/20261205T173151765392Z/`

Trained models:

`results/checkpoints/EXP-R/20261205T173151765392Z/`

Evaluation files:

- `evaluation/random_baseline.csv`
- `evaluation/ppo_seed_101.csv`
- `evaluation/ppo_seed_201.csv`
- `evaluation/ppo_seed_301.csv`
- `evaluation/policy_summary.csv`
- `evaluation/aggregate_summary.json`

Additional evidence:
- Seed-specific training logs.
- Seed-specific training summaries.
- Run configuration and metadata.
- Model SHA-256 hashes.

### Outstanding archival tasks

- [ ] Verify all seed-specific training summaries.
- [ ] Archive Zoo monitor CSVs and resolved configurations.
- [ ] Record exact evaluation implementation commit.
- [ ] Review public logs for personal filesystem information.
- [ ] Generate complete training and evaluation figures.
- [ ] Commit raw results and analysis.
- [ ] Include trained checkpoints in supplementary materials.

### Conclusion

EXP-R successfully reproduced the documented continuous-control
performance of the inherited PPO configuration in a descriptive
sense.

No further Pendulum hyperparameter tuning or training is required
unless an implementation or reproducibility issue is identified.

Next: implement and verify the multi-patient SimGlucose environment
and common controller action interface.

---

## Current Experimental Environment

| Component | Version |
|---|---|
| Python | 3.11.9 |
| pip | 26.3 |
| setuptools | 65.5.0 (preserved constraint) |
| SimGlucose | 0.2.11 |
| Gym | 0.9.4 |
| Gymnasium | 0.29.1 |
| NumPy | 1.26.4 |
| pandas | 2.2.3 |
| SciPy | 1.17.1 |
| matplotlib | 3.11.2 |
| Stable-Baselines3 | 2.3.2 |
| PyTorch | 2.3.1+cpu |
| RL Baselines3 Zoo | [PENDING] |
| Training device | CPU |
| Experimental thread setting | [PENDING] |

The complete dependency lock, rather than this summary table,
will define the reproducible experimental environment.

---

## Current Open Items

### Immediate engineering tasks

- [ ] Compare original and post-installation simulator trajectories.
- [ ] Export updated RL dependency lock.
- [ ] Archive PPO diagnostic terminal output.
- [ ] Record exact compatible Zoo version and source revision.
- [ ] Verify the documented Pendulum benchmark configuration.
- [ ] Verify evaluation protocol and interpretation of published SD.
- [ ] Establish independent training and evaluation seed manifests.
- [ ] Execute formal multi-seed EXP-R benchmark reproduction.

### Simulator and controller development

- [ ] Implement common simulator action execution interface.
- [ ] Verify actual pump action bounds, units and applied actions.
- [ ] Verify reference-controller execution and meal timing.
- [ ] Implement multi-patient Gymnasium adapter.
- [ ] Freeze disjoint patient and scenario partitions.
- [ ] Verify deterministic reset across multiple seeds.
- [ ] Verify identical exogenous disturbances across different actions.
- [ ] Test fallback equivalence at zero and full deferral.
- [ ] Implement episode termination and truncation accounting.
- [ ] Train and evaluate single PPO glucose-control pilot.
- [ ] Measure actual glucose-control PPO throughput.

### Scientific protocol

- [ ] Finalise observation representation and normalisation.
- [ ] Finalise action representation and disagreement definition.
- [ ] Establish training budget using development data.
- [ ] Finalise primary deferral operating point.
- [ ] Finalise matched-rate comparison procedure and tolerance.
- [ ] Finalise evaluation metrics and missing-time sensitivity.
- [ ] Finalise patient-level statistical analysis.
- [ ] Freeze protocol before held-out population evaluation.

### Compliance and literature

- [ ] Resolve virtual patient parameter provenance and licence terms.
- [ ] Record licences corresponding to final dependency versions.
- [ ] Confirm module-leader approval and Canvas deadline.
- [ ] Verify source-paper and benchmark references.
- [ ] Review closest related literature and establish contribution.
- [ ] Include AI acknowledgement in README and final paper.
- [ ] Complete mandatory coursework submission checklist.

---

## Project Milestones

| Milestone | Target | Status |
|---|---|---|
| Isolated simulator installation | Initial development | Complete |
| Simulator API audit | Initial development | Complete |
| Deterministic 24-hour smoke test | Initial development | Complete |
| RL stack installation | Initial development | Complete |
| Simulator functional regression | Initial development | Complete |
| PPO runtime diagnostic | Initial development | Complete |
| Published benchmark reproduction | Development phase | Pending |
| Glucose PPO pilot go/no-go | Revised date pending | Pending |
| Protocol freeze | 2026-12-13 | Pending |
| Experiment freeze | 2027-01-03 | Pending |
| Target submission | 2027-01-08 | Pending |
| Coursework deadline | 2027-01-11 | Confirm on Canvas |

---

## Research Integrity

Every reported quantitative result must originate from an executed,
logged experiment and be traceable to raw outputs.

Generative AI is used for coding assistance, methodological discussion,
debugging and documentation support. It is not a source of experimental
results.

The final README and paper will contain the required AI acknowledgement,
including the actual tools and versions used and the confirmation
sentence specified in the coursework brief.

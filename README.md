# Disagreement-guided policy deferral under population shift

Imperial College London
BIOE70077 — Reinforcement Learning for Bioengineers
Academic year 2026–27

## 1. Coursework task

This project investigates whether disagreement between
independently trained Proximal Policy Optimisation (PPO)
controllers improves the allocation of interventions by a
reference controller during simulated glucose regulation
under virtual-population shift.

The primary comparison evaluates disagreement-guided
deferral against random deferral using the same underlying
PPO ensemble and reference controller.

The primary outcome is the paired difference in observed
time below 70 mg/dL, expressed in percentage points.

The study uses simulated virtual patients exclusively.
It does not establish clinical safety, effectiveness or
suitability for medical deployment.

## 2. Source method and upstream implementations

The inherited reinforcement learning algorithm is PPO.

Schulman, J., Wolski, F., Dhariwal, P., Radford, A. and
Klimov, O. (2017).
Proximal Policy Optimization Algorithms.
https://arxiv.org/abs/1707.06347

Stable-Baselines3, version 2.3.2:
https://github.com/DLR-RM/stable-baselines3

RL Baselines3 Zoo, version 2.3.0:
https://github.com/DLR-RM/rl-baselines3-zoo

Experimental Zoo revision:
e06914e9835b8f3233b18d59943b1464b89ddb90

Published benchmark:
https://github.com/DLR-RM/rl-baselines3-zoo/blob/e06914e9835b8f3233b18d59943b1464b89ddb90/benchmark.md

SimGlucose, version 0.2.11:
https://github.com/jxx123/simglucose

Experimental SimGlucose revision:
a6f6777586c860457a2a1e6cce6d0bd3fd33d1cc

Gymnasium, version 0.29.1:
https://github.com/Farama-Foundation/Gymnasium

## 3. Inherited and original work

Inherited components include:

- Stable-Baselines3 PPO implementation.
- RL Baselines3 Zoo benchmark and training configuration.
- Gymnasium environment interfaces.
- SimGlucose physiological simulation, virtual patients,
  sensor, pump and basal-bolus reference controller.
- Supporting open-source numerical and plotting libraries.

The project's original engineering and experimental work
includes:

- A Gymnasium-compatible glucose-control environment adapter.
- Observation-history construction.
- Learned action transformation.
- Reward and premature-termination handling.
- Independent PPO ensemble construction.
- Disagreement, random and observable-risk deferral.
- Validation-based intervention calibration.
- Patient and scenario partitioning.
- Paired population-shift evaluation.
- Realised intervention-rate sensitivity analysis.
- Disagreement informativeness analysis.
- Exploratory baseline recovery experiments.
- Controller behaviour and learning diagnostics.
- Statistical analysis, verification and figure generation.

The inherited PPO implementation was not modified.

## 4. Repository structure

- configs/ — experiment and publication configurations.
- manifests/ — patient, scenario and training seed assignments.
- src/ — original environment, controller and analysis code.
- scripts/ — training, evaluation, analysis and reporting.
- tests/ — automated regression tests.
- results/raw/ — original experimental results and logs.
- results/processed/ — derived numerical results and provenance.
- figures/ — generated publication figures.
- licences/ — retained upstream licence notices.
- protocol.md — experimental design and amendments.
- research_log.md — chronological research record.
- NOTICE_third_party.md — attribution and dependency information.
- requirements-lock.txt — recorded dependency environment.

## 5. Software environment

Original system:

- Windows 11, 64-bit.
- Intel Core i7-13700H.
- Python 3.11.9.
- PyTorch 2.3.1+cpu.
- Stable-Baselines3 2.3.2.
- Gymnasium 0.29.1.
- RL Baselines3 Zoo 2.3.0.
- SimGlucose 0.2.11.

The complete dependency snapshot is recorded in
requirements-lock.txt.

Run all commands from the repository root.

Windows Command Prompt installation:

```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m pip check
```

Git is required for the pinned source dependencies.

### Installation verification

The recorded dependency environment was independently
installed into a new Python 3.11.9 virtual environment
on 22 December 2026.

The installation command was:

    python -m pip install -r requirements.txt

The installation completed successfully.

The dependency compatibility check reported no broken
requirements.

Imports of PyTorch, Gymnasium, Stable-Baselines3,
SimGlucose, RL Baselines3 Zoo, pandas and NumPy
were successful.

The complete regression suite was subsequently executed
using the reconstructed environment.

- Tests executed: 407
- Tests passed: 407
- Runtime: 48.543 seconds
- Exit code: 0

The reconstructed environment used PyTorch 2.3.1+cpu,
Stable-Baselines3 2.3.2 and Gymnasium 0.29.1.

This verification was performed in a fresh virtual
environment within the existing experimental checkout.
Independent reconstruction from the final repository
snapshot is reported separately.

The benchmark training wrapper also requires a local Zoo
checkout at the experimental revision.

```cmd
git clone https://github.com/DLR-RM/rl-baselines3-zoo.git scratch\rl-baselines3-zoo
git -C scratch\rl-baselines3-zoo checkout e06914e9835b8f3233b18d59943b1464b89ddb90
```

## 6. Data and model availability

SimGlucose is installed from the pinned upstream source.

The virtual-patient parameter files are accessed through
the installed simulator. They are not independently
redistributed in this repository.

The submission includes experimental configurations,
episode-level numerical results, analysis outputs,
provenance and verification records.

Large trajectory files and trained model checkpoints are
retained separately.

Full experimental archive:
[PENDING — insert accessible archive URL.]

Archive checksum:
[PENDING — insert archive SHA-256.]

Extract archived experimental files into their original
repository-relative paths before running commands that
require them.

The archive preserves the original experiment and run
identifiers.

## 7. Benchmark reproduction — EXP-R

The benchmark reproduces the documented PPO result on
Pendulum-v1.

Configuration:

configs/exp_r_pendulum.json

Training seeds: 101, 201 and 301.

Requested transitions per policy: 100,000.

Actual transitions per policy: 102,400.

Evaluation episodes per policy: 750.

Training:

```cmd
python -m scripts.train_pendulum --config configs\exp_r_pendulum.json
```

Evaluation and analysis:

```cmd
python -m scripts.evaluate_pendulum --run-dir results\raw\EXP-R\<RUN_ID>
python -m scripts.analyse_pendulum --run-dir results\raw\EXP-R\<RUN_ID>
```

Replace <RUN_ID> with the generated training run directory.

The archived experiment identifier is:

20261205T173151765392Z

The published mean return was -172.225.

The reproduced mean across three training seeds was
-176.684, with a between-seed sample SD of 6.678.

The relative absolute discrepancy was approximately 2.59%.

The published episode-level SD and reproduced
between-training-seed SD measure different quantities.

## 8. Main glucose-control experiment

The main experiment used five disjoint ensembles of five
independently trained PPO members.

Training seeds: 1001–1025.

Each member received 250,000 requested transitions and
251,904 actual transitions.

Main configurations:

- configs/exp_1_environment.json
- configs/exp_1_ensemble_training.json
- configs/exp_2a_validation_scores.json
- configs/exp_2b_gate_calibration.json
- configs/exp_3_heldout.json

The learned controller used an observation history of
20 decisions, a two-layer 64-unit tanh network, an
actor-critic PPO implementation and a terminal-corrected
negative-risk reward.

Main PPO settings:

- Learning rate: 0.0003.
- Rollout length: 2,048.
- Batch size: 64.
- Epochs: 10.
- Discount factor: 0.99.
- GAE lambda: 0.95.
- Clip range: 0.2.

The complete configuration files are authoritative.

Patient partition:

- Six training adults.
- Two validation adults.
- Two held-out adults.
- Ten held-out adolescents.
- Ten held-out children.

Separate scenario seed ranges were used for training,
validation and testing.

Episode horizon: 1,440 minutes, corresponding to 480
controller decisions.

Controller systems:

- A: Predesignated single PPO member.
- B: Ungated ensemble mean.
- C: Disagreement-guided deferral.
- D: Privileged basal-bolus reference.
- F: Random deferral.
- G: Observable-risk-guided deferral.

The intervention threshold and comparator parameters were
calibrated using validation data.

Original training sequence:

```cmd
python -m scripts.train_ensemble prepare
python -m scripts.train_ensemble run --workers 2
python -m scripts.train_ensemble verify
```

Validation and calibration:

```cmd
python -m scripts.collect_validation_scores --config configs\exp_2a_validation_scores.json
python -m scripts.calibrate_gates --config configs\exp_2b_gate_calibration.json
```

Held-out evaluation sequence:

```cmd
python -m scripts.evaluate_heldout prepare
python -m scripts.evaluate_heldout preflight
python -m scripts.evaluate_heldout smoke
python -m scripts.evaluate_heldout run --workers 3
python -m scripts.evaluate_heldout verify
```

These are the experimental workflow commands. The original
pipeline contains frozen run references and integrity checks.

Use a separate working copy for independent retraining.
Existing frozen experiment outputs must be preserved.

[PENDING — document the tested procedure for creating
fresh calibration and evaluation references in a separate
checkout.]

## 9. Analysis from archived experimental results

The main held-out analysis and rate-matching analysis use
the archived evaluation configuration and evaluation index.

```cmd
python -m scripts.analyse_heldout
python -m scripts.analyse_rate_matching
python -m scripts.analyse_disagreement --config configs\exp_4c_disagreement.json
python -m scripts.analyse_failure_mechanisms --config configs\exp_4d_failure.json
python -m scripts.analyse_failure_trajectories --config configs\exp_4d_temporal.json
```

New analysis runs create their own output directories.

Publication generation uses the archived, registered
analysis identifiers in configs/publication.json.

## 10. Exploratory recovery experiments

The original glucose-control baseline failed the
prespecified competence criteria.

The recovery experiments investigated alternative
architectures, GAE settings, action parameterisations
and training budgets.

These investigations were performed separately from
the original held-out comparison.

The recovery register contains 30 unique final policies,
600 validation episodes and 284,763 observed decisions.

Recovery analysis:

```cmd
python -m scripts.analyse_recovery_summary --config configs\recovery_summary.json
python -m scripts.analyse_recovery_mechanisms --config configs\recovery_mechanisms.json
```

The recovery configurations and source run references
are recorded in configs/ and research_log.md.

[PENDING — add the verified training and evaluation
command matrix for EXP-7B through EXP-7H.]

## 11. Regenerating figures

Use the original registered experimental evidence and
publication manifests.

```cmd
python -m scripts.plot_training_diagnostics
python -m scripts.plot_primary_results
python -m scripts.plot_recovery_and_informativeness
python -m scripts.plot_aggregate_performance
python -m scripts.plot_rate_sensitivity
python -m scripts.plot_failure_trajectories
```

The scripts generate PDF, SVG and PNG figures with
associated provenance records.

Figure numbering:

1. Learning curves.
2. Primary paired outcomes.
3. Disagreement informativeness.
4. Recovery outcomes.
5. Learning and responsiveness.
6. Critic diagnostics.
7. Aggregate performance and paired improvement.
8. Intervention-rate sensitivity.

Supplementary trajectories are provided for each cohort.

## 12. Regenerating numerical tables

```cmd
python -m scripts.build_evidence_tables
python -m scripts.build_reproduction_tables
```

Outputs:

- results/processed/PUBLICATION/tables/
- results/processed/PUBLICATION/reproduction_tables/

CSV files retain numerical results for inspection.
LaTeX fragments provide manuscript table inputs.

## 13. Verification

Regression tests:

```cmd
python -m unittest discover -s tests -v
```

Archived evidence verification:

```cmd
python -m scripts.check_main_checkpoints
python -m scripts.check_figure_files
python -m scripts.audit_final_evidence
```

The original regression execution recorded 407 passing
tests in 25.414 seconds.

Verification of checkpoints and raw trajectories requires
the full experimental archive.

SHA-256 verification establishes agreement with recorded
file digests. It does not independently establish the
scientific validity of the experimental design.

## 14. Computational expenditure

| Stage | Policies | Transitions | Worker-hours |
|---|---:|---:|---:|
| Pendulum | 3 | 307200 | 0.070 |
| Main glucose | 25 | 6297600 | 21.072 |
| Recovery | 30 | 12847104 | 60.650 |
| Total | 58 | 19451904 | 81.792 |

Worker-hours are cumulative recorded training durations.

Development pilots and separate evaluation workloads
are excluded from these consolidated totals.

Actual elapsed time depends on available hardware,
parallelism and simulator throughput.

## 15. Limitations

- The main glucose policies did not satisfy the original
  competence criteria.
- The reference controller has privileged access to
  simulator information.
- Ensemble disagreement is an uncertainty proxy.
- Realised intervention rates differed across controllers.
- Interpolated rate matching is restricted to measured
  common support.
- Premature termination limits interpretation of
  observed-time glucose outcomes.
- Five independent ensemble replicates limit statistical
  precision.
- Recovery studies are exploratory and separate from the
  original held-out evaluation.
- All results concern virtual patients and simulation.

## 16. Licence and attribution

See NOTICE_third_party.md and licences/ for upstream
licence information.

Inherited implementations remain subject to their
respective licences.

No separate redistribution rights are claimed for
upstream virtual-patient parameter files.

## 17. Generative AI acknowledgement

I used ChatGPT [insert actual model/version]
(OpenAI, https://chatgpt.com/) to assist with experimental
planning, understanding reinforcement learning methods,
Python implementation, debugging, statistical analysis,
visualisation, reproducibility checks and preparation
of written material.

[Identify additional tools, agents, plugins or MCP servers
used, their providers, sources and specific roles.]

I confirm that the submitted work is my own and that
every reported result comes from my own logged runs.

## 18. Collaboration statement

[Insert an accurate statement describing any collaboration
or confirming independent work where applicable.]

## 19. Submission revision


Repository:
https://github.com/BenTJones/bioe70077-glucose-deferral

Submission commit:
[PENDING — final submission revision.]
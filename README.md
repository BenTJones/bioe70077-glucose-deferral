# Can PPO policy disagreement guide deferral in glucose control under population shift?

Ben Jones · Imperial College London · BIOE70077 Reinforcement Learning for Bioengineers · 2026–27

[Repository](https://github.com/BenTJones/bioe70077-glucose-deferral) · [Protocol](protocol.md) · [Research log](research_log.md) · [Third-party notices](NOTICE_third_party.md)

**Research simulation only.** All patients are virtual. The results do not establish clinical safety or effectiveness.

[Quick check](#4-quick-check-without-training-or-checkpoints) · [Restore data](#5-restore-external-evidence) · [Figures and tables](#7-regenerate-the-manuscript-figures-and-tables) · [Training](#10-original-benchmark-and-main-experiment-commands) · [Limitations](#limits-on-interpretation)

## Research documentation

- [Research summary](RESEARCH_SUMMARY.md) — concise chronological
  account of the experimental decisions, principal findings,
  protocol amendments and supporting evidence.
- [Experimental protocol](protocol.md) — study design, evaluation
  procedures and documented amendments.
- [Full research log](research_log.md) — contemporaneous record
  of development, experiments, unsuccessful approaches,
  verification and corrections.

## 1. Research question and findings

Five independently trained policies each recommend an insulin dose. Their mean is the default action. When the recommendations differ substantially, a gate can transfer the next three-minute decision to a basal–bolus controller. Does choosing these moments improve glucose control compared with requesting help at random?

I trained on six adults, calibrated on two different adults and evaluated on 22 unseen patients. The primary comparison used identical trained ensembles and the same backup. Only the intervention rule changed. The nominal intervention target was 10% of decisions.

The primary outcome was **observed time below 70 mg/dL (TBR70)**. Negative differences favour disagreement. All differences are in percentage points (pp).

| Held-out cohort | Patients | Disagreement minus random TBR70 | 95% bootstrap interval | Difference in deferral rate | Ensembles within ±2 pp of random rate |
|---|---:|---:|---:|---:|---:|
| Adult | 2 | +3.27 | Descriptive only | −3.96 | 2/5 |
| Adolescent | 10 | +1.49 | [−0.95, +3.88] | +3.75 | 2/5 |
| Child | 10 | −0.46 | [−4.65, +2.83] | +11.16 | 0/5 |

**Disagreement showed no reliable advantage over random deferral.** In adolescents, disagreement reduced observed TBR70 by 0.76 pp relative to the ungated ensemble, yet random deferral achieved lower TBR70 while intervening less frequently. In children, both gates observed less than 40% of scheduled time on average. The small difference in recorded TBR70 cannot establish which controller would perform better over a full day.

Current sensor glucose ranked new low-glucose events better than disagreement in 14 of 15 ensemble–cohort comparisons. These comparisons share five ensembles. Predicting an event and identifying an opportunity to prevent it are different tasks.

## 2. Start here

| Goal | Required material | Instructions |
|---|---|---|
| Inspect the primary comparison | Tracked CSVs and figures | [Primary differences](results/processed/EXP-4/primary/20261215T150439276023Z/paired_contrasts.csv) · [Controller outcomes](results/processed/EXP-4/primary/20261215T150439276023Z/cohort_summary.csv) · [Main figure](figures/fig02_primary_results.pdf) |
| Recalculate the headline differences | Python and tracked episode records | Sections 3–4 |
| Check models, analyse archived trajectories and regenerate plots | Git checkout, dependencies and external evidence | Sections 5–7 |
| Inspect how the policies were trained and evaluated | Configurations, manifests and original run records | Sections 8–11 |

The recorded experimental snapshot is [59f50f0](https://github.com/BenTJones/bioe70077-glucose-deferral/tree/59f50f0547253e0bc938b95bcaa1028a53cdb615). The final submission revision is **[submission-v1.0](https://github.com/BenTJones/bioe70077-glucose-deferral/tree/submission-v1.0)**. Use the revision named in the paper when checking the submission. Documentation and table-generation code may postdate the experimental snapshot.

### Repository contents

| Path | Purpose |
|---|---|
| [src/](src/) | Environment, policies, gates, rollout and measurement code |
| [configs/](configs/) and [manifests/](manifests/) | Experiment settings, patient allocation, scenario banks and seeds |
| [scripts/](scripts/) and [tests/](tests/) | Training, evaluation, analysis, plotting, audits and regression tests |
| [results/raw/](results/raw/) | Run-specific configurations, logs, summaries and episode records. Some files are external. |
| [results/processed/](results/processed/) | Evaluation indices, derived results, statistical comparisons and provenance |
| [figures/](figures/) | PDF, SVG and PNG exports and per-figure provenance JSON |
| [results/processed/PUBLICATION/](results/processed/PUBLICATION/) | Publication manifests, tables and verification reports |
| [requirements.txt](requirements.txt) and [requirements-lock.txt](requirements-lock.txt) | Installer entry point and recorded dependency versions |

## 3. Installation

The recorded platform was Windows 11 x64, Intel Core i7-13700H, 16 GB RAM, Python 3.11.9 and CPU-only PyTorch 2.3.1. Use Git and the Windows Python launcher. Commands below are for **Windows Command Prompt**, run from the repository root unless stated otherwise. Stop if a command fails.

From a new parent directory, clone the repository. Some analyses record Git metadata or compare historical revisions, so use a full clone for those steps.

```cmd
git clone https://github.com/BenTJones/bioe70077-glucose-deferral.git
cd bioe70077-glucose-deferral
git rev-parse HEAD
git status --short
```

Select the submission tag named in the paper before installing. If using the supplementary ZIP for file inspection, start in the extracted folder containing this README. A ZIP alone does not supply Git history.

```cmd
py -3.11 -m venv .venv
call .venv\Scripts\activate.bat
python --version
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch, gymnasium, stable_baselines3, simglucose, rl_zoo3, pandas, numpy; print(torch.__version__, gymnasium.__version__, stable_baselines3.__version__)"
```

Expected version output for the three printed packages is `2.3.1+cpu 0.29.1 2.3.2`. The installer includes the CPU wheel index and the lock file. Git is needed for the pinned Zoo and SimGlucose dependencies. The simulator supplies its parameter files through the installed package.

## 4. Quick check without training or checkpoints

Run this command from the root to recompute the three primary differences from the archived episode rows. It pairs one C episode with one F episode for each ensemble, patient and scenario, then averages the paired differences. The design has equal numbers of scenarios for every patient and ensemble. The command checks the expected row count and pairing before reporting results.

```cmd
python -c "import pandas as pd; d=pd.read_csv('results/processed/EXP-4/primary/20261215T150439276023Z/primary_episodes.csv'); assert len(d)==5720; x=d[d.controller.isin(['C','F'])].pivot(index=['cohort','ensemble_id','patient_name','episode_seed'],columns='controller',values='tbr_70_pct'); assert len(x)==1100 and x.notna().all().all(); print((x.C-x.F).groupby(level='cohort').mean().round(2))"
```

Expected output is adolescent `1.49`, adult `3.27` and child `-0.46`. This check uses recorded episodes and does not estimate confidence intervals. For uncertainty and missing-time bounds, see Section 6.

Run the regression suite from the activated environment.

```cmd
python -m unittest discover -s tests -v
```

On 22 December 2026, 407 tests passed in the original environment (25.414 s) and in a newly installed environment (48.543 s). Both used the existing experimental working tree. See [the recorded test output](results/processed/PUBLICATION/verification/clean_environment_tests.txt). These timings do not establish that a fresh clone contains every required file. If a data-dependent check fails, record the missing path and verify the restoration in Section 5.

## 5. Restore external evidence

| Item | Location |
|---|---|
| External experimental archive | **[Ben_Jones_experimental_evidence.zip](https://github.com/BenTJones/bioe70077-glucose-deferral/releases/download/evidence-v1/Ben_Jones_experimental_evidence.zip) (1,227,008,862 bytes)** |
| SHA-256 verification | **[File manifest](https://github.com/BenTJones/bioe70077-glucose-deferral/releases/download/evidence-v1/Ben_Jones_experimental_evidence.json) · [SHA-256 file](https://github.com/BenTJones/bioe70077-glucose-deferral/releases/download/evidence-v1/Ben_Jones_experimental_evidence.sha256) · SHA-256: `7ad64ab55cea7a4e4f9a07137b30c0e71f12acfc0dd19f43af58575f99116872`** |

The full local raw-results directory measured 2,148.56 MiB before compression. The experimental snapshot tracked 1,230 of its 2,617 files. Git also excluded the top-level `results/checkpoints/` tree. File counts describe the working copy and do not specify which files a particular analysis needs.

1. Download the evidence for the same revision as the paper. Use the actual downloaded filename in the command below.
2. Compare the output with the published SHA-256 digest before extraction. Stop on any difference.
3. Extract into a separate folder first. Preserve the paths beneath `results/` and the original run identifiers. Merge the missing files into a disposable clone. Do not create `results/results/` or replace files that differ without investigating.
4. Check for `results/checkpoints/EXP-R/` and the nested glucose run files under `results/raw/`. These include model ZIPs, checkpoint subdirectories and `steps.csv` or `steps.csv.gz` trajectories. Restoring just the top-level checkpoint folder is insufficient.

```cmd
set /p "ARCHIVE=Full path to downloaded archive without quotes: "
certutil -hashfile "%ARCHIVE%" SHA256
```

Run verification before regenerating anything. The scripts may write updated reports, so keep the original reports in a separate copy.

```cmd
python -m scripts.check_main_checkpoints
python -m scripts.check_figure_files
python -m scripts.audit_final_evidence
```

Compare with the [recorded verification reports](results/processed/PUBLICATION/verification/). The closure audit recorded 25 main checkpoints, 30 recovery checkpoints, 59 held-out jobs, 12,980 held-out episodes, 177 held-out evidence files and 33 figure exports. A checksum confirms file identity. It does not establish that a scientific conclusion is valid.

## 6. Analyse the archived runs

Use a working copy with the original run structure and evidence restored. No optimisation, recalibration or new held-out simulation is needed for these commands.

```cmd
python -m scripts.analyse_pendulum --run-dir results\raw\EXP-R\20261205T173151765392Z
python -m scripts.analyse_heldout
python -m scripts.analyse_rate_matching
python -m scripts.analyse_disagreement --config configs\exp_4c_disagreement.json
python -m scripts.analyse_failure_mechanisms --config configs\exp_4d_failure.json
python -m scripts.analyse_failure_trajectories --config configs\exp_4d_temporal.json
python -m scripts.analyse_recovery_summary --config configs\recovery_summary.json
python -m scripts.analyse_recovery_mechanisms --config configs\recovery_mechanisms.json
```

The held-out analyses use [the frozen design](configs/exp_3_heldout.json) and [evaluation index](results/processed/EXP-3/evaluation_index.json). Recovery inputs are listed in [the recovery register](configs/recovery_summary.json). Keep the registered outputs when comparing with newly generated analyses. A new timestamp does not automatically change the inputs in [publication.json](configs/publication.json).

| Analysis | Registered results beneath `results/processed/` |
|---|---|
| Main outcomes, patient contrasts and sensitivity bounds | [EXP-4/primary/20261215T150439276023Z/](results/processed/EXP-4/primary/20261215T150439276023Z/) |
| Intervention-rate interpolation | [EXP-4/rate_matching/20261215T155626380054Z/](results/processed/EXP-4/rate_matching/20261215T155626380054Z/) |
| Event prediction and incomplete windows | [EXP-4/disagreement/20261215T205651516660Z/](results/processed/EXP-4/disagreement/20261215T205651516660Z/) |
| Recovery condition summaries | [RECOVERY-SUMMARY/20261220T235939678855Z/](results/processed/RECOVERY-SUMMARY/20261220T235939678855Z/) |

For the two shifted cohorts the primary analysis resamples patients and ensembles independently, retaining paired scenarios (10,000 replicates, seed 730077). The 95% percentile intervals are conditional on the ten scenarios. Separately, extreme bounds count every missing interval as below range or none as below range. Rate sensitivity uses interpolation within the measured range for each ensemble. No ensemble is excluded from the primary contrast for missing the rate tolerance.

For event prediction, `scripts/analyse_disagreement.py` uses ungated trajectories. A positive event is any simulated blood glucose below 70 mg/dL during the next ten three-minute intervals. Incident windows require preceding simulated glucose of at least 70 mg/dL. Incomplete windows are excluded and counted. Hidden glucose supplies retrospective labels and eligibility. The gate sees sensor readings. Average precision differences are reported with paired variation across five ensembles.

## 7. Regenerate the manuscript figures and tables

Use the registered analysis IDs in `configs/publication.json`. The source records are in `results/processed/PUBLICATION/manifests/`. In a copy with those manifests and their input data restored, run the following commands from the repository root. Preserve the distributed exports and provenance before running scripts that write to the same filenames.

```cmd
python -m scripts.plot_training_diagnostics
python -m scripts.plot_primary_results
python -m scripts.plot_recovery_and_informativeness
python -m scripts.plot_aggregate_performance
python -m scripts.plot_rate_sensitivity
python -m scripts.plot_failure_trajectories
python -m scripts.check_figure_files
```

The original asset numbers are stable identifiers. The manuscript uses a different order. Each stem has a PDF, SVG, PNG and `_provenance.json` record. Use the PDF exports for typesetting.

| Manuscript | Source PDF | Evidence shown |
|---|---|---|
| Fig. 1 | [fig01_learning_curves](figures/fig01_learning_curves.pdf) | Pendulum and glucose training |
| Fig. 2 | [fig02_primary_results](figures/fig02_primary_results.pdf) | TBR70, intervention frequency and completion |
| Fig. 3 | [fig08_rate_sensitivity](figures/fig08_rate_sensitivity.pdf) | Interpolation at comparable intervention rates |
| Fig. 4 | [fig03_disagreement_informativeness](figures/fig03_disagreement_informativeness.pdf) | Event ranking on ungated trajectories |
| Fig. 5 | [fig04_recovery_outcomes](figures/fig04_recovery_outcomes.pdf) | Exploratory validation outcomes |
| Fig. 6 | [fig05_learning_and_responsiveness](figures/fig05_learning_and_responsiveness.pdf) | Training budget and insulin response |

Additional assets are `fig06_critic_diagnostics`, `fig07_aggregate_performance` and `figS01_trajectories_*` for adults, adolescents and children. Each figure's provenance record identifies its original inputs. The corresponding preparation scripts are `prepare_benchmark_curves.py`, `prepare_training_sources.py` and `prepare_publication_sources.py` under `scripts/`. Compare registered sources before switching to a new analysis ID.

### Tables

```cmd
python -m scripts.build_evidence_tables
python -m scripts.build_reproduction_tables
python scripts\regenerate_tables.py > "%TEMP%\BIOE70077_tables_III_VI.tex"
```

The first two commands generate the original [evidence tables](results/processed/PUBLICATION/tables/) and [benchmark and settings tables](results/processed/PUBLICATION/reproduction_tables/). Their file numbers refer to the publication pipeline. The third command uses the companion script [regenerate_tables.py](scripts/regenerate_tables.py). It formats the revised manuscript's numerical tables directly from the registered CSVs, writing LaTeX to the temporary directory and diagnostic counts to the terminal.

| Manuscript | Source and calculation |
|---|---|
| I | Literature comparison assembled from the cited studies. No experimental run is involved. |
| II | PPO configuration comparison. Check `T1_settings.csv`, the pinned Zoo `hyperparams/ppo.yml` and `configs/exp_1_members/E01_M01.json`. |
| III | Primary `cohort_summary.csv`, `ensemble_summary.csv` and `primary_episodes.csv`. Sample SD describes five training replicates. |
| IV | `paired_contrasts.csv` and paired differences from `ensemble_summary.csv`. The intervals and missing-time bounds describe distinct uncertainties. |
| V | Incident rows of the EXP-4 disagreement `cohort_summary.csv`. |
| VI | Validation rows of `recovery_condition_summary.csv`. Historical controls are reused. A single seed has no between-seed SD. |

The table script also checks the 5,720 primary episode rows and counts the 155,892 deferrals that changed delivered insulin. Averaging C minus F across scenarios and ensembles within patient gives lower observed TBR70 for C in 0/2 adults, 1/10 adolescents and 8/10 children.

## 8. Sources and original contribution

The reinforcement learning method is [Schulman et al., Proximal Policy Optimization Algorithms (2017)](https://arxiv.org/abs/1707.06347). I used the [Stable-Baselines3 implementation described by Raffin et al. (2021)](https://jmlr.org/papers/v22/20-1364.html).

| Component | Experimental version and source | Role |
|---|---|---|
| Stable-Baselines3 | [2.3.2](https://github.com/DLR-RM/stable-baselines3/tree/v2.3.2) | Unmodified PPO implementation |
| RL Baselines3 Zoo | [2.3.0, e06914e9835b8f3233b18d59943b1464b89ddb90](https://github.com/DLR-RM/rl-baselines3-zoo/tree/e06914e9835b8f3233b18d59943b1464b89ddb90) | Pendulum training settings and [published benchmark](https://github.com/DLR-RM/rl-baselines3-zoo/blob/e06914e9835b8f3233b18d59943b1464b89ddb90/benchmark.md) |
| Gymnasium | [0.29.1](https://github.com/Farama-Foundation/Gymnasium/tree/v0.29.1) | Environment API and Pendulum-v1 |
| SimGlucose | [0.2.11, a6f6777586c860457a2a1e6cce6d0bd3fd33d1cc](https://github.com/jxx123/simglucose/tree/a6f6777586c860457a2a1e6cce6d0bd3fd33d1cc) | Physiology, virtual patients, meals, sensor, pump and basal–bolus reference |
| RL4T1D | [ea9e1723b1d0961474887af3de2f683c941881bd](https://github.com/RL4H/RL4T1D/tree/ea9e1723b1d0961474887af3de2f683c941881bd) | Methodological reference for the fixed-history LSTM. PPO execution remained in SB3. |

I built the environment adapter, observation and action transformations, terminal reward, experimental partitions, ensemble and intervention rules, calibration and evaluation pipeline. I also designed the paired comparisons, rate and missing-time sensitivity analyses, failure diagnostics, exploratory recovery studies and reporting workflow. The main contribution is the controlled comparison of **when** a fixed ensemble transfers control under population shift.

See [licences/](licences/) and [NOTICE_third_party.md](NOTICE_third_party.md). The notice distinguishes the initial licence audit from the experimental pins above. The virtual-patient and device parameter CSVs are accessed through SimGlucose and are not separately distributed here. No additional rights over third-party data or code are asserted.

## 9. Experimental design

### Partitioning and environment

| Partition | Virtual patients | Scenario seeds |
|---|---|---|
| Training | Adults 001, 002, 006, 007, 009, 010 | 100000–109999 |
| Validation | Adults 004, 005 | Bank 200000–200099, main comparisons 200000–200009 |
| Held out | Adults 003, 008, adolescents 001–010 and children 001–010 | Bank 300000–300099, main comparisons 300000–300009 |

Adult 001 was reserved for development and training. The remaining adults were shuffled with Python seed 70077. See [patient splits](manifests/patient_splits.json), [scenario splits](manifests/scenario_splits.json) and [ensemble seeds](manifests/ensemble_seeds.json). The comparison pairs the same patient and scenario across controllers. Threshold selection used validation intervention rates. Test outcomes did not select thresholds, checkpoints or members.

The [main environment](configs/exp_1_environment.json) uses a simulated Dexcom sensor and Insulet pump. A day contains 480 three-minute decisions. Each main policy sees 21 sensor readings, 20 prior delivered rates and 20 validity flags. Scaling is fixed. Patient identity, clock time and meal announcements are excluded. The normalised action maps to 0–0.1 U/min basal delivery. The reward penalises sensor-derived risk and charges the remaining discounted maximum costs at physiological failure. The policies observe sensor glucose, while evaluation measures simulated blood glucose.

### Controllers and budgets

| ID | Controller |
|---|---|
| A | Predesignated first member of each ensemble |
| B | Mean action of five policies |
| C | B with deferral above a sample-SD threshold on policy actions |
| D | Simulator basal–bolus reference alone |
| F | B with random deferral |
| G | B with deferral at low current sensor glucose |

B, C, F and G share the same trained members. C, F and G use the same backup. A requires one fifth of an ensemble's training. D has patient and meal information and bolus authority unavailable to the learned policies. It ran once per patient–scenario pair.

Five disjoint ensembles used seeds 1001–1025. Main PPO settings were two 64-unit tanh layers for each network, learning rate 0.0003, 2,048 steps per rollout, batch size 64, 10 epochs, discount 0.99, GAE parameter 0.95 and clipping coefficient 0.2. The request for 250,000 steps completed 123 rollouts or 251,904 transitions per policy.

EXP-2 used nominal 5%, 10% and 20% targets. The 45 target selections correspond to 43 distinct settings because two ensembles reused a G setting. The complete frozen sweep used 15 C, 15 F and 18 G candidates plus five A, five B and one D. Each of 59 jobs covered 22 patients and ten scenarios. The 10% primary subset contains 26 jobs.

## 10. Original benchmark and main experiment commands

**The commands below document the training workflow.** Run them only in a separate research checkout. The supplied snapshot already contains configurations, indices and completed records. Several commands intentionally refuse to overwrite these, and training can require a clean Git state. For checking reported results use Sections 4–7.

<details>
<summary>Expand benchmark, development and held-out workflow commands</summary>

### EXP-R · Pendulum-v1

The benchmark wrapper requires a local checkout of the Zoo source in addition to the installed package.

```cmd
git clone https://github.com/DLR-RM/rl-baselines3-zoo.git scratch\rl-baselines3-zoo
git -C scratch\rl-baselines3-zoo checkout e06914e9835b8f3233b18d59943b1464b89ddb90
python -m scripts.train_pendulum --config configs\exp_r_pendulum.json
```

For a new run, enter the newly generated training directory relative to the repository root, including the timestamp. The archived identifier is `20261205T173151765392Z`.

```cmd
set /p "PENDULUM_RUN=New Pendulum training directory: "
python -m scripts.evaluate_pendulum --run-dir "%PENDULUM_RUN%"
python -m scripts.analyse_pendulum --run-dir "%PENDULUM_RUN%"
```

Training seeds were 101, 201 and 301. Four environments and 1,024 steps per rollout yielded 102,400 actual transitions for a request of 100,000. Each final policy ran deterministically for 750 episodes on reset seeds 10000–10749. Random action seeds started at 20000. The published agent achieved −172.225 mean return (episode SD 104.159). The three training seeds averaged −176.684 (between-seed sample SD 6.678), a 2.59% absolute discrepancy relative to the magnitude of the reference. These SDs measure different sources of variation.

### EXP-0 and EXP-5B · Development and diagnostics

Individual glucose runs use the following training and evaluation entry points. An example development configuration is shown. Set the directory to the actual new run printed by the trainer.

```cmd
python -m scripts.train_glucose --config configs\exp_0_reward_terminal_A.json
set /p "GLUCOSE_RUN=New glucose training directory: "
python -m scripts.evaluate_glucose --run-dir "%GLUCOSE_RUN%"
```

The development variants are in `configs/exp_0_*.json`. EXP-5B used the three configurations in `configs/exp_5b_action_range/`. The research log records selection decisions and post-hoc diagnostics. The main policies missed the original competence criterion. The decision to proceed with fixed imperfect policies is recorded in the protocol.

### EXP-1 through EXP-3 · Ensemble, calibration and evaluation

The following is the original stage order. Preparation creates designs and must be skipped where those designs already exist. Independent re-execution needs a separate set of run paths and provenance records.

```cmd
python -m scripts.train_ensemble prepare
python -m scripts.train_ensemble run --workers 2
python -m scripts.train_ensemble verify
python -m scripts.collect_validation_scores --config configs\exp_2a_validation_scores.json
python -m scripts.calibrate_gates --config configs\exp_2b_gate_calibration.json
python -m scripts.evaluate_heldout prepare
python -m scripts.evaluate_heldout preflight
python -m scripts.evaluate_heldout smoke
python -m scripts.evaluate_heldout run --workers 3
python -m scripts.evaluate_heldout verify
```

**Frozen run dependencies.** The snapshot is designed to verify registered experiments. A fresh end-to-end retraining sequence has not been independently verified. In particular, running the above block consecutively on a fresh clone can stop at the existing-design or source checks.

1. EXP-1 preparation uses the recorded EXP-0 terminal-A source. The main design is `configs/exp_1_ensemble_training.json`. EXP-2A reads `results/processed/EXP-1/checkpoint_index.json`. A new training study needs its own verified index.
2. The original EXP-2A source ends in `score_collection/20261214T133831811935Z`. Both `configs/exp_2b_gate_calibration.json` (`source_run`) and the path check in `scripts/calibrate_gates.py` bind that run.
3. In `scripts/evaluate_heldout.py`, `SCORE_SOURCE` identifies that score run and `SOURCE` identifies `gate_calibration/20261214T145137767591Z`. An independent study must bind both to its own verified outputs and regenerate the held-out design before evaluation. Changing a JSON path alone is insufficient.
4. Keep original provenance and integrity checks intact. Do not mix new checkpoints with archived thresholds or substitute new files under old identifiers. Use the new study's own evaluation index for analysis. The recorded [EXP-3 configuration](configs/exp_3_heldout.json) is authoritative for the submitted comparison.

</details>

## 11. Exploratory recovery experiments

Recovery used training and adult validation data only. There were 30 unique policies and 600 validation episodes. No condition passed every advancement criterion. None replaced a policy in the held-out comparison.

| Stage | Question | New policies and seeds | Comparator |
|---|---|---|---|
| 7B | Does a fixed-history LSTM help after single-adult training? | 2, seed 7101 | MLP versus LSTM |
| 7D | Does the result transfer to population training? | 10, seeds 7201–7205 | Five matched MLP and LSTM pairs |
| 7E | Does extending credit assignment help? | 3, seeds 7201–7203 | GAE λ 0.97 versus 7D LSTM at 0.95 |
| 7F | Does changing the action mapping or ceiling help? | 9, seeds 7201–7203 | F1–F3 versus the reused 7D LSTM (F0) |
| 7G | Does scaling by a patient's basal rate help? | 3, seeds 7201–7203 | Relative versus 7D absolute MLP |
| 7H | Does a longer budget help? | 3, seeds 7201–7203 | 2,015,232 transitions versus 251,904 for F1 |

The following commands describe the original stages for independent research. They are unnecessary for the archived analysis. Use separate outputs and preserve the matched historical controls. The loops use a single percent sign in interactive CMD. Double it in a batch file. Check every run before starting the next stage.

<details>
<summary>Expand the recovery commands for EXP-7B through EXP-7H</summary>

### 7B and 7D

```cmd
python -m scripts.prep_recovery_feasibility --config configs\exp_7b_feasibility.json --stage prepare
python -m scripts.prep_recovery_feasibility --config configs\exp_7b_feasibility.json --stage preflight
python -m scripts.train_glucose --config configs\exp_7b_r0.json
python -m scripts.train_glucose --config configs\exp_7b_r1.json
python -m scripts.eval_recovery_feasibility --config configs\exp_7b_feasibility.json
python -m scripts.prep_recovery_population --config configs\exp_7d_population.json
for %F in (configs\exp_7d_members\*.json) do python -m scripts.train_glucose --config "%F"
python -m scripts.eval_recovery_population --config configs\exp_7d_population.json --stage audit
python -m scripts.eval_recovery_population --config configs\exp_7d_population.json --stage evaluate
python -m scripts.eval_recovery_population --config configs\exp_7d_population.json --stage summarise
```

### 7E

```cmd
python -m scripts.prep_recovery_gae --config configs\exp_7e_gae.json
for %F in (configs\exp_7e_members\*.json) do python -m scripts.train_glucose --config "%F"
```

Run the two lines below once for each new 7E training directory beneath `results/raw/EXP-7E/LSTM_7201/`, `LSTM_7202/` and `LSTM_7203/`. Supply the complete repository-relative path including the run timestamp.

```cmd
set /p "GAE_RUN=New 7E training directory: "
python -m scripts.evaluate_glucose --run-dir "%GAE_RUN%"
```

After all three validation runs finish, run `python -m scripts.analyse_recovery_gae --config configs\exp_7e_gae.json`.

### 7F and 7G

```cmd
python -m scripts.prep_recovery_action_space --config configs\exp_7f_action_space.json
python -m scripts.preflight_recovery_action_space --config configs\exp_7f_action_space.json
for %F in (configs\exp_7f_members\*.json) do python -m scripts.train_glucose --config "%F"
python -m scripts.eval_recovery_action_space --config configs\exp_7f_action_space.json --stage audit
python -m scripts.eval_recovery_action_space --config configs\exp_7f_action_space.json --stage evaluate
python -m scripts.eval_recovery_action_space --config configs\exp_7f_action_space.json --stage summarise
python -m scripts.prep_recovery_patient_relative --config configs\exp_7g_patient_relative.json
for %F in (configs\exp_7g_members\*.json) do python -m scripts.train_glucose --config "%F"
python -m scripts.eval_recovery_patient_relative --config configs\exp_7g_patient_relative.json --stage audit
python -m scripts.eval_recovery_patient_relative --config configs\exp_7g_patient_relative.json --stage evaluate
python -m scripts.eval_recovery_patient_relative --config configs\exp_7g_patient_relative.json --stage summarise
```

### 7H

```cmd
python -m scripts.prep_recovery_long_budget --config configs\exp_7h_long_budget.json
for %F in (configs\exp_7h_members\*.json) do python -m scripts.train_glucose --config "%F"
python -m scripts.eval_recovery_long_budget --config configs\exp_7h_long_budget.json --stage audit
```

The 7H wrapper has audit and summary stages. Validate each new long-budget run individually with the following two lines, once per seed under `results/raw/EXP-7H/F1_LONG_7201/` through `F1_LONG_7203/`.

```cmd
set /p "LONG_RUN=New 7H training directory: "
python -m scripts.evaluate_glucose --run-dir "%LONG_RUN%"
```

After all three validations, run `python -m scripts.eval_recovery_long_budget --config configs\exp_7h_long_budget.json --stage summarise`. The archived recovery summaries reference specific source runs. An independent study must register its own source identifiers before aggregating new results.

</details>

## 12. Compute and interpretation

| Training stage | Policies | Transitions | Worker-hours |
|---|---:|---:|---:|
| Pendulum | 3 | 307,200 | 0.070 |
| Main glucose | 25 | 6,297,600 | 21.072 |
| Recovery | 30 | 12,847,104 | 60.650 |
| **Total** | **58** | **19,451,904** | **81.792** |

Worker-hours sum per-process training durations on the hardware in Section 3. Concurrent workers can reduce elapsed time. The totals exclude development pilots, the separate action-range diagnostic and evaluation. No runtime estimate for an independent complete reproduction has been measured.

### Limits on interpretation

- The baseline failed the original competence criterion. The comparison cannot establish whether deferral would benefit an already competent controller.
- Shared policy errors can yield low disagreement. The score is not a calibrated probability of harm.
- The backup has privileged inputs. A nominal 10% target did not equalise realised intervention rates. Interpolation does not recreate the trajectories of an exactly budgeted policy.
- Physiological termination leaves later glucose unobserved. Compare TBR70 with completion, termination, time in range, high glucose and insulin exposure.
- Five ensembles and two held-out adults limit precision. Overlapping prediction windows are dependent. Recovery repeatedly used the same validation patients.
- EXP-7B lacks a contemporaneous register of processed-file hashes. A later distribution checksum verifies the archived copy only.

## 13. Acknowledgements and collaboration

I used ChatGPT ([OpenAI](https://chatgpt.com/), **Sol 6.2 and Astra 6.3**) for planning, understanding extra reinforcement learning theory, code implementation, debugging, statistical analysis, visualisation and writing assistance. The experimental results come from the project runs.

I confirm that the submitted work is my own and that every reported result comes from my own logged runs.
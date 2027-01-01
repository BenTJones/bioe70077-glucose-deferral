# Research log summary | PPO deferral in simulated glucose control

Ben Jones · Imperial College London · BIOE70077 · 2026–27

**Question.** When a learned insulin controller encounters unfamiliar virtual patients, does disagreement between its policies identify better moments to request help than random selection?

**Finding.** Disagreement showed no reliable advantage over random deferral. The clearest example came from adolescents. Disagreement reduced observed time below 70 mg/dL by 0.76 percentage points (pp) relative to the ensemble acting alone, yet increased it by 1.49 pp relative to random deferral. Both intervals included zero. The comparison with random assistance changed what could be attributed to the intervention rule.

This retrospective summary records the decisions that affected interpretation. The [dated research log](research_log.md) retains the original plans, amendments, unsuccessful runs and corrections. The [protocol](protocol.md) records the experimental design. The [README](README.md) gives reproduction instructions.

## 30 November–5 December 2026 | Benchmark reproduction

I retained the Stable-Baselines3 PPO implementation and the RL Baselines3 Zoo configuration at revision `e06914e9`. On Pendulum-v1, three final policies trained with seeds 101, 201 and 301 each completed 102,400 transitions and were evaluated on the same 750 initial states.

The mean return was −176.684 (between-seed SD 6.678), 2.59% from the published mean of −172.225 in relative magnitude. The published SD of 104.159 describes episodes from one agent. These quantities measure different sources of variation. This checked the training and evaluation pipeline before the glucose experiments.

**Evidence** · [EXP-R run](results/raw/EXP-R/20261205T173151765392Z/) · [Benchmark tables](results/processed/PUBLICATION/reproduction_tables/)

## 5–13 December | Simulator development and protocol amendment

I built an environment adapter around SimGlucose and checked reset behaviour, patient and scenario separation, sensor histories, pump delivery and fallback behaviour. Each 24-hour simulation allowed 480 three-minute decisions. The learned controller received recent sensor measurements and insulin delivery history. The basal–bolus backup also had access to patient and meal information.

The original risk-difference reward could give equal undiscounted returns to trajectories with identical endpoints despite different exposure to low glucose. I switched to a per-interval risk cost and penalised physiological failure over the remaining horizon. A longer observation history with clock information failed the matched-seed selection rule, so I retained the one-hour history.

**Protocol amendment.** The learned baseline missed the original competence requirement. I proceeded because the same frozen policies could still support a controlled comparison of different intervention rules. The findings apply to these imperfect controllers. They cannot establish how a competent ensemble would respond to deferral.

**Evidence** · [Observation comparison](results/processed/EXP-0-OBS/) · [Main environment](configs/exp_1_environment.json)

## 13–15 December | Training, calibration and held-out evaluation

Adult 001 was reserved for development. Seed 70077 determined the allocation of the remaining adults. Training used adults 001, 002, 006, 007, 009 and 010. Validation used 004 and 005. The test set comprised adults 003 and 008, ten adolescents and ten children. Training, validation and test scenarios came from disjoint banks.

I trained five groups of five PPO policies using seeds 1001–1025. Each policy completed 251,904 transitions. During evaluation, the ensemble normally applied the mean recommendation. At selected decisions a backup controller supplied the action. The gates used disagreement, random selection or current sensor glucose.

I calibrated the gates on validation adults using realised intervention frequencies at nominal targets of 5%, 10% and 20%. The primary target was 10%. I froze the operating points before held-out evaluation. The full sweep covered 59 jobs, 12,980 episodes and 4,086,029 observed decisions. The primary subset contained 5,720 episodes.

**Evidence** · [Patient manifest](manifests/patient_splits.json) · [Checkpoint index](results/processed/EXP-1/checkpoint_index.json) · [Held-out design](configs/exp_3_heldout.json) · [Evaluation index](results/processed/EXP-3/evaluation_index.json)

## 15 December | Primary analysis and failure investigation

The primary outcome was the percentage of observed intervals with simulated blood glucose below 70 mg/dL (TBR70). Differences are disagreement minus random deferral. Negative TBR70 differences favour disagreement. The intervals resample patients and ensembles while retaining paired scenarios.

| Cohort | TBR70 difference (pp) | 95% bootstrap interval (pp) | Deferral difference (pp) | Ensembles within ±2 pp of random rate |
|---|---:|---:|---:|---:|
| Adults | +3.27 | Descriptive only, two patients | −3.96 | 2/5 |
| Adolescents | +1.49 | [−0.95, +3.88] | +3.75 | 2/5 |
| Children | −0.46 | [−4.65, +2.83] | +11.16 | 0/5 |

In adolescents, interpolation at comparable intervention rates retained the direction of the primary estimate across the five ensembles on average (+2.21 pp). For children, both gates observed less than 40% of planned time on average. Extreme assumptions about missing time gave full-day difference bounds of −62.43 to +63.67 pp. The small observed advantage in children is therefore inconclusive.

On ungated trajectories, current sensor glucose ranked new low-glucose events within 30 minutes better than disagreement in 14 of 15 ensemble–cohort comparisons. These comparisons reuse five ensembles. An event can be predictable when it is already difficult to prevent. The analysis could not determine whether earlier intervention would have changed an individual outcome.

**Evidence** · [Primary contrasts](results/processed/EXP-4/primary/20261215T150439276023Z/paired_contrasts.csv) · [Rate sensitivity](results/processed/EXP-4/rate_matching/20261215T155626380054Z/primary_matches.csv) · [Event prediction](results/processed/EXP-4/disagreement/20261215T205651516660Z/)

## 15–21 December | Exploratory recovery

I investigated baseline failure using training and adult validation data. Historical controls were counted once. The recovery register contains 30 unique policies and 600 validation episodes. No candidate advanced to held-out evaluation.

| Experiment | Main observation |
|---|---|
| EXP-7B/D · Fixed-history LSTM | A promising single-adult result reversed under population training. The MLP achieved higher time in range in all five matched seeds. |
| EXP-7E · Advantage estimation | Increasing the GAE parameter reduced mean TBR70 by 4.35 pp while time above 180 mg/dL rose by 4.38 pp. |
| EXP-7F · Action mapping and ceiling | None of 57,358 expanded-ceiling evaluation decisions exceeded the original 0.1 U/min ceiling. |
| EXP-7G · Patient-relative delivery | Zero observed TBR70 coincided with a 15.87 pp reduction in time in range and ten upper-bound failures. |
| EXP-7H · Eightfold training budget | Mean TBR70 fell by 1.81 pp and time in range fell by 0.16 pp. No seed improved both outcomes. |

No recovery policy satisfied all criteria. Repeated use of the same validation patients limits generalisation. EXP-7B lacks a contemporaneous processed-output hash register.

**Evidence** · [Recovery summary](results/processed/RECOVERY-SUMMARY/20261220T235939678855Z/) · [Behaviour and learning diagnostics](results/processed/RECOVERY-MECHANISMS/)

## 22 December | Experimental closure

The benchmark, main study and recovery suite comprised 58 trained policies, 19,451,904 transitions and 81.79 cumulative training worker-hours, excluding development pilots and separate evaluation workloads. The original and rebuilt Python environments each passed 407 tests on the same working tree. The closure audit checked 25 main and 30 recovery checkpoints, 177 held-out evidence files, 33 figure exports, 21 numerical evidence outputs and eight reproduction-table outputs.

All findings concern virtual patients. These experiments establish no clinical safety or effectiveness claim. Later distribution checks are separate from the experimental results and are recorded against their respective repository revisions.

**Evidence** · [Verification reports](results/processed/PUBLICATION/verification/) · [Figure exports](figures/)

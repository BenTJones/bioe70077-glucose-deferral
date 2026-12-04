\## LOG-0001 2026-11-30 Environment

\- Topic: SimGlucose PPO uncertainty-guided deferral

\- Python 3.11 was not installed at first. Installed 3.11.9; venv at .venv.

\- simglucose 0.2.11 installed from commit a6f6777586c860457a2a1e6cce6d0bd3fd33d1cc (no git tags exist upstream).

\- Pre-pinned numpy 1.26.4 and pandas 2.2.3 as a precaution. Not tested without them. Deviation.

\- gymnasium 0.29.1. gym 0.9.4 also installed (simglucose dependency). pip check: no broken requirements.

\- Audit output: 30 patients (adolescent#001-010, adult#001-010, child#001-010). Params: Quest, pump, sensor, vpatient CSVs. No Gymnasium registry ids for simglucose. Gymnasium class is spelled T1DSimGymnaisumEnv upstream.

\- HEADs seen 2026-11-30 (NOT final pins): SB3 95a40163..., Zoo d802099a..., Gymnasium 69eae3b0...

\- Licence evidence and parameter CSV terms: \[PENDING]. Gymnasium env API: \[PENDING].



\## LOG-0002 2026-11-30 Upstream API and licence audit



\- Experiment: EXP-0 — simulator and environment verification.

\- Inspected installed SimGlucose source using `scripts/audit\_simglucose\_api.py`. Source copies stored locally in `scratch/upstream\_src/`, excluded from Git.

\- Verified Gymnasium class: `T1DSimGymnaisumEnv` (upstream spelling).

\- Constructor accepts `patient\_name`, `custom\_scenario`, `reward\_fun`, `seed` and `render\_mode`.

\- Reset signature: `reset(seed=None, options=None)`.

\- Gymnasium wrapper exposes basal-only insulin control.

\- BBController produces separate basal and bolus actions and uses patient-specific parameters and meal information. Treat as a privileged reference controller.

\- Gymnasium reset does not explicitly propagate its seed to the underlying legacy simulator. Deterministic replay requires verification.

\- Retrieved upstream LICENSE files at recorded revisions for SimGlucose, SB3, RL Baselines3 Zoo and Gymnasium. All contain MIT licence terms.

\- Copyright holders: SimGlucose — Jinyu Xie (2017); SB3 and Zoo — Antonin Raffin (2019); Gymnasium — OpenAI (2016), Farama Foundation (2022).

\- Licence files stored in `licences/`.

\- SB3, Zoo and Gymnasium audited revisions are not necessarily the final experimental versions.

\- Separate provenance and licensing terms for patient parameter CSVs remain \[PENDING].

\- Initial repository commit: `349ad53`. Push to `origin/main` succeeded.



\## LOG-0003 2026-12-04 Simulator interaction and action-interface audit



\- Experiment: EXP-0.

\- Successfully constructed, reset and stepped the Gymnasium environment using adult#001 and constructor seed 42.

\- Observation space: Box(0.0, 1000.0, (1,), float32).

\- Action space: Box(0.0, 30.0, (1,), float32).

\- Sampling interval: 3 minutes.

\- Initial CGM: 124.65735 mg/dL.

\- Initial simulated BG: 139.863126 mg/dL.

\- First-step zero-action reward: 0.023102783.

\- First-step termination and truncation: False.

\- Inspected `simglucose/simulation/env.py` and `simglucose/actuator/pump.py`.

\- Basal and bolus actions undergo separate pump quantisation and clipping before being summed.

\- Therefore, summing BBController outputs and submitting them through the basal-only Gymnasium interface cannot be assumed equivalent to native basal-bolus execution.

\- Simulator termination condition: interval-averaged simulated BG below 10 or above 600 mg/dL.

\- Default reward: difference between consecutive CGM-derived risk values.

\- Simulator returns interval-averaged BG and CGM values, alongside additional diagnostic information.

\- Latent physiological state and simulated BG must not be exposed to learned policies.

\- Common action execution interface and fallback equivalence tests remain \[PENDING].



\## LOG-0004 2026-12-04 Deterministic simulator smoke test



\- Experiment: EXP-0.

\- Objective: verify complete episode execution, deterministic replay and initial simulator throughput.

\- Script: `scripts/smoke\_simglucose.py`.

\- Configuration: `configs/smoke\_simglucose.json`.

\- Command: `python scripts\\smoke\_simglucose.py --config configs\\smoke\_simglucose.json`.

\- Patient: adult#001.

\- Constructor seed: 42.

\- Policy: fixed zero-action diagnostic; no learning or glucose-responsive control.

\- Planned horizon: 1440 simulated minutes.

\- Sampling interval: 3 minutes.

\- Repeats: two fresh simulator instances with identical configuration.



\*\*Results:\*\*

\- Completed decision steps: 480.

\- Simulated duration: 1440 minutes.

\- Terminated: False.

\- Truncated: False.

\- Horizon reached: True.

\- Runtime, rollout 1: 4.3681062 s.

\- Runtime, rollout 2: 4.6022940 s.

\- Mean episode runtime: approximately 4.4852 s.

\- First-rollout throughput: 109.8874 environment steps/s.

\- Deterministic replay check: True.



\*\*Raw evidence:\*\* `results/raw/EXP-0/smoke/20261204T223440400267Z/`



\*\*Interpretation:\*\*

\- Successful execution of a complete 24-hour simulated episode.

\- Identical recorded trajectories demonstrate deterministic replay for this particular patient, seed, fixed action sequence and software environment.

\- The measured throughput provides an initial estimate of simulator-only computational cost.

\- No evidence of PPO learning, effective glucose regulation or clinical safety is established by this experiment.



\*\*Limitations:\*\*

\- Only one virtual patient, one seed and one action sequence tested.

\- Repeats are deterministic engineering checks, not independent statistical replicates.

\- Identical exogenous disturbances under different controller actions remain unverified.

\- Full basal-bolus reference-controller execution remains untested.

\- Actual PPO training throughput remains \[PENDING].

\- Hardware details and exact execution commit remain to be documented.



\*\*Status:\*\* Simulator smoke-test milestone passed. EXP-0 remains open pending environment adapter, fallback verification and PPO pilot.



\*\*Next:\*\* Establish a compatible SB3/Zoo environment and reproduce the documented Pendulum-v1 PPO benchmark.


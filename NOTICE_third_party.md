# Third-party software and attribution

The versions below identify the experimental dependencies and the architecture reference. The licence links point to the upstream versions used for this project. The corresponding licence texts, including copyright notices, are retained in this repository.

| Component | Version or role | Source revision | Licence evidence |
|---|---|---|---|
| SimGlucose | 0.2.11 | [a6f67775](https://github.com/jxx123/simglucose/tree/a6f6777586c860457a2a1e6cce6d0bd3fd33d1cc) | [MIT upstream](https://raw.githubusercontent.com/jxx123/simglucose/a6f6777586c860457a2a1e6cce6d0bd3fd33d1cc/LICENSE) · [copy](licences/simglucose_a6f67775_LICENSE.txt) |
| Stable-Baselines3 | 2.3.2 | [v2.3.2](https://github.com/DLR-RM/stable-baselines3/tree/v2.3.2) | [MIT upstream](https://raw.githubusercontent.com/DLR-RM/stable-baselines3/v2.3.2/LICENSE) · [copy](licences/stable-baselines3_v2.3.2_LICENSE.txt) |
| RL Baselines3 Zoo | 2.3.0 | [e06914e9](https://github.com/DLR-RM/rl-baselines3-zoo/tree/e06914e9835b8f3233b18d59943b1464b89ddb90) | [MIT upstream](https://raw.githubusercontent.com/DLR-RM/rl-baselines3-zoo/e06914e9835b8f3233b18d59943b1464b89ddb90/LICENSE) · [copy](licences/rl-baselines3-zoo_e06914e9_LICENSE.txt) |
| Gymnasium | 0.29.1 | [v0.29.1](https://github.com/Farama-Foundation/Gymnasium/tree/v0.29.1) | [MIT upstream](https://raw.githubusercontent.com/Farama-Foundation/Gymnasium/v0.29.1/LICENSE) · [copy](licences/Gymnasium_v0.29.1_LICENSE.txt) |
| RL4T1D | method reference | [ea9e1723](https://github.com/RL4H/RL4T1D/tree/ea9e1723b1d0961474887af3de2f683c941881bd) | [MIT upstream](https://raw.githubusercontent.com/RL4H/RL4T1D/ea9e1723b1d0961474887af3de2f683c941881bd/LICENSE.txt) · [copy](licences/RL4T1D_ea9e1723_LICENSE.txt) |

## Scope of reuse

Stable-Baselines3 supplies PPO. RL Baselines3 Zoo supplies the Pendulum benchmark settings. Gymnasium supplies the environment interface. SimGlucose supplies the simulator, devices, virtual patients and basal–bolus reference. Upstream implementations were left unchanged. RL4T1D informed the fixed-history LSTM design. The recovery experiments ran with Stable-Baselines3.

The original dependency audit of 30 November 2026 used upstream repository snapshots. The earlier licence files remain in licences/ for traceability. The table above identifies the versions relevant to the experiments. See requirements-lock.txt for the wider dependency list.

## Simulator data

The simulator reads Quest.csv, vpatient_params.csv, sensor_params.csv and pump_params.csv from the [pinned SimGlucose package](https://github.com/jxx123/simglucose/tree/a6f6777586c860457a2a1e6cce6d0bd3fd33d1cc). No separate data licence has been established here. This project does not distribute standalone copies of those parameter files or purport to grant rights over them. The supplied experimental records are simulation outputs. No real patient records were used.

## Original coursework

Ben Jones developed the project-specific adapter, experiments, controllers, analysis and reporting code for BIOE70077. No separate open-source licence is granted here for the original coursework. Third-party licences and applicable rights remain unchanged.

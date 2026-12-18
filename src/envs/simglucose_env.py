from src.envs.rewards import negative_risk_terminal
import json
from datetime import datetime
from pathlib import Path
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from simglucose.patient.t1dpatient import T1DPatient
from simglucose.sensor.cgm import CGMSensor
from simglucose.actuator.pump import InsulinPump
from simglucose.simulation.scenario_gen import RandomScenario
from simglucose.simulation.env import T1DSimEnv
from simglucose.controller.base import Action
from src.envs.scenario_seeds import (
    load_scenario_manifest,
    sample_episode_seed,
    validate_episode_seed,
    derive_component_seeds
)
from src.envs.patient_calibration import (
    nominal_basal_from_patient,
    patient_relative_mapping,
)
from src.envs.observation_history import ObservationHistory
from src.envs.action_mapping import ActionMapping
from simglucose.simulation.env import risk_index

root = Path(__file__).resolve().parents[2]

class GlucoseControlEnv(gym.Env):
    metadata = {"render_modes": []}
    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        manifest_path = root / config["patient_manifest"]
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        partition = config["partition"]
        self.scenario_manifest = load_scenario_manifest(
            config["scenario_manifest"]
        )

        self.patients = self._partition_patients(
            manifest,
            partition,
        )

        if not self.patients:
            raise ValueError("Empty patient partition")

        training_patient = config.get("training_patient")

        if training_patient is not None:
            if partition != "train":
                raise ValueError(
                    "Training-patient restriction requires "
                    "the training partition"
                )

            if not isinstance(training_patient, str):
                raise ValueError(
                    "Training patient must be a string"
                )

            if training_patient not in self.patients:
                raise ValueError(
                    "Requested patient is outside "
                    "the training partition"
                )

            self.patients = (training_patient,)

        self.horizon_minutes = int(config["horizon_minutes"])
        if self.horizon_minutes <= 0:
            raise ValueError("Horizon must be positive")

        if config["reward"] not in (
            "inherited_risk_diff",
            "negative_risk",
            "negative_risk_terminal",
        ):
            raise ValueError("Unsupported reward configuration")

        if config["reward"] == "negative_risk_terminal":
            gamma = float(config["reward_gamma"])
            scale = float(config["reward_risk_scale"])

            if not np.isfinite(gamma) or not 0 < gamma <= 1:
                raise ValueError("Invalid reward gamma")

            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("Invalid reward risk scale")

        pump = InsulinPump.withName(config["pump"])
        self.max_basal = float(pump._params["max_basal"])
        self.max_bolus = float(pump._params["max_bolus"])

        self.action_mode = config.get(
            "learned_action_mode", "absolute"
        )

        if self.action_mode not in (
            "absolute",
            "patient_relative",
        ):
            raise ValueError("Unsupported action mode")

        self.nominal_basal = None

        if self.action_mode == "patient_relative":

            if config["learned_action_min"] != 0.0:
                raise ValueError(
                    "Patient-relative mapping requires zero minimum"
                )

            if config.get("learned_action_curvature", 0.0) != 0.0:
                raise ValueError("Patient-relative mapping requires affine actions")        
        
        self.action_mapping = ActionMapping(
            minimum=config["learned_action_min"],
            maximum=config["learned_action_max"],
            curvature=config.get("learned_action_curvature", 0.0),
        )

        if self.action_mapping.minimum < float(
            pump._params["min_basal"]
        ):
            raise ValueError("Learned minimum below pump limit")

        if self.action_mapping.maximum > self.max_basal:
            raise ValueError("Learned maximum exceeds pump limit")

        self.action_space = self.action_mapping.action_space

        self.history = ObservationHistory(
            history_steps=config["history_steps"],
            insulin_scale=config.get(
                "insulin_history_scale", 1.0
            ),
            include_clock=config.get(
                "include_clock", False
            ),
        )

        self.observation_space = self.history.observation_space

        self.sim = None
        self.patient_name = None
        self.component_seeds = None
        self.elapsed_minutes = 0
        self.episode_seed = None
        self.last_step = None
        self.episode_finished = True


    @staticmethod
    def _partition_patients(manifest, partition):
        if partition not in ("train", "validation"):
            raise ValueError(
                "Only development partitions are enabled"
            )

        return tuple(manifest[partition])
    
    @staticmethod
    def derive_seeds(episode_seed):
        sequence = np.random.SeedSequence(episode_seed)
        children = sequence.spawn(3)

        return {
            name: int(child.generate_state(1)[0])
            for name, child in zip(
                ["patient", "sensor", "scenario"],
                children
            )
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = {} if options is None else dict(options)
        requested_patient = options.get("patient_name")

        if requested_patient is None:
            patient_name = str(
                self.np_random.choice(self.patients)
            )
        else:
            patient_name = requested_patient

        if patient_name not in self.patients:
            raise ValueError(
                f"Patient {patient_name} is not permitted "
                f"in partition {self.config['partition']}"
            )

        requested_seed = options.get("episode_seed")
        if requested_seed is None:
            episode_seed = sample_episode_seed(
                self.scenario_manifest,
                self.config["partition"],
                self.np_random
            )
        else:
            if (
                isinstance(requested_seed, bool)
                or not isinstance(
                    requested_seed, (int, np.integer)
                )
            ):
                raise ValueError("Episode seed must be an integer")

            episode_seed = int(requested_seed)

        validate_episode_seed(
            self.scenario_manifest,
            self.config["partition"],
            episode_seed
        )

        self.close()
        self.patient_name = patient_name
        self.episode_seed = episode_seed
        self.component_seeds = self.derive_seeds(
            episode_seed
        )

        patient = T1DPatient.withName(
            patient_name,
            random_init_bg=self.config["random_initial_bg"],
            seed=self.component_seeds["patient"]
        )
        if self.action_mode == "patient_relative":

            basal = nominal_basal_from_patient(patient)

            mapping = patient_relative_mapping(
                nominal_basal=basal,
                absolute_maximum=min(
                    self.config["learned_action_max"],
                    self.max_basal,
                ),
            )

            self.nominal_basal = basal
            self.action_mapping = mapping
            
        sensor = CGMSensor.withName(
            self.config["sensor"],
            seed=self.component_seeds["sensor"]
        )

        pump = InsulinPump.withName(
            self.config["pump"]
        )

        start_time = datetime(
            2018, 1, 1,
            int(self.config["start_hour"])
        )

        scenario = RandomScenario(
            start_time=start_time,
            seed=self.component_seeds["scenario"]
        )

        self.sim = T1DSimEnv(
            patient,
            sensor,
            pump,
            scenario
        )

        self.last_step = self.sim.reset()
        self.elapsed_minutes = 0
        self.sample_time = float(self.sim.sample_time)
        if self.sample_time <= 0:
            raise RuntimeError("Invalid sampling interval")

        if self.horizon_minutes % self.sample_time != 0:
            raise ValueError(
                "Horizon must be divisible by sample time")

        self.episode_finished = False

        observation = self.history.reset(
            self.last_step.observation.CGM,
            clock_minutes=(
                60.0 * self.config["start_hour"]
            ),
        )

        info = self._info(self.last_step)
        return observation, info

    def _info(self, result):
        info = dict(result.info)
        info.pop("patient_state", None)
        info.update({
            "patient_name": self.patient_name,
            "episode_seed": self.episode_seed,
            "component_seeds": dict(self.component_seeds),
            "elapsed_minutes": self.elapsed_minutes
        })
        if self.action_mode == "patient_relative":
            info["nominal_basal"] = self.nominal_basal
            info["learned_action_maximum"] = (
                self.action_mapping.maximum
            )
        
        return info

    def step(self, action):

        if self.action_mode == "patient_relative":

            if self.nominal_basal is None or self.episode_finished:
                raise RuntimeError(
                    "Patient calibration requires an active episode"
                )

        native_action = self.action_mapping.to_native(action)

        return self.step_native(native_action)

    def step_native(self, action):
        if self.sim is None or self.episode_finished:
            raise RuntimeError(
                "Reset required before stepping"
            )

        basal = float(action.basal)
        bolus = float(action.bolus)

        if not np.isfinite([basal, bolus]).all():
            raise ValueError("Non-finite native action")

        requested_action = Action(
            basal=basal,
            bolus=bolus
        )

        pre_action_cgm = float(
            self.last_step.observation.CGM
        )

        applied_basal = float(
            self.sim.pump.basal(basal)
        )

        applied_bolus = float(
            self.sim.pump.bolus(bolus)
        )

        result = self.sim.step(requested_action)

        self.elapsed_minutes += self.sample_time
        self.last_step = result
        terminated = bool(result.done)
        truncated = bool(
            self.elapsed_minutes >= self.horizon_minutes
            and not terminated
        )

        self.episode_finished = terminated or truncated

        applied_insulin_rate = float(
            self.sim.insulin_hist[-1]
        )
        observation = self.history.append(
            cgm=result.observation.CGM,
            applied_insulin_rate=applied_insulin_rate,
            clock_minutes=(
                60.0 * self.config["start_hour"]
                + self.elapsed_minutes
            ),
        )
        info = self._info(result)

        info.update({
            "pre_action_cgm": pre_action_cgm,
            "requested_basal": basal,
            "requested_bolus": bolus,
            "applied_basal": applied_basal,
            "applied_bolus": applied_bolus,
            "applied_insulin_rate": applied_insulin_rate,
            "horizon_reached": bool(
                self.elapsed_minutes >= self.horizon_minutes
            )
        })
        
        reward = float(result.reward)
        reward_mode = self.config["reward"]

        if reward_mode in ("negative_risk", "negative_risk_terminal"):
            _, _, risk = risk_index(
                [float(result.observation.CGM)],
                1,
            )

            if reward_mode == "negative_risk":
                reward = -float(risk)

            else:
                completed_steps = int(
                    round(self.elapsed_minutes / self.sample_time)
                )

                horizon_steps = int(
                    round(self.horizon_minutes / self.sample_time)
                )

                reward = negative_risk_terminal(
                    risk=float(risk),
                    completed_steps=completed_steps,
                    horizon_steps=horizon_steps,
                    terminated=terminated,
                    gamma=float(self.config["reward_gamma"]),
                    risk_scale=float(self.config["reward_risk_scale"]),
                )

        return (
            observation,
            reward,
            terminated,
            truncated,
            info
        )

    def close(self):
        if self.sim is not None:
            self.sim.render(close=True)
            self.sim = None

        self.nominal_basal = None
        self.episode_finished = True

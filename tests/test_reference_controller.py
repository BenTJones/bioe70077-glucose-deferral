import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from simglucose.controller.basal_bolus_ctrller import BBController
from src.agents.reference_controller import ReferenceController
from src.envs.simglucose_env import GlucoseControlEnv

root = Path(__file__).resolve().parents[1]
class TestReferenceController(unittest.TestCase):
    def setUp(self):
        path = root / "configs" / "glucose_env_dev.json"
        self.config = json.loads(
            path.read_text(encoding="utf-8")
        )
        self.env = GlucoseControlEnv(self.config)
        self.options = {
            "patient_name": "adult#001",
            "episode_seed": 100000
        }

        self.reference = ReferenceController()
        self.inherited = BBController()
        self.env.reset(
            seed=42,
            options=self.options
        )

    def tearDown(self):
        self.env.close()

    def test_reset_semantics(self):
        with patch.object(
            self.reference._controller,
            "reset"
        ) as reset:
            self.reference.reset()
            reset.assert_called_once_with()

    def test_initial_action_equivalence(self):
        step = self.env.last_step
        self.assertEqual(step.info["meal"], 0)
        expected = self.inherited.policy(
            step.observation,
            step.reward,
            step.done,
            **step.info
        )

        actual = self.reference.predict_from_step(step)

        self.assertEqual(actual, expected)
        self.assertEqual(actual.bolus, 0.0)

    def test_positive_meal_equivalence(self):
        step = self.env.last_step

        info = dict(step.info)
        info["meal"] = 1.0

        synthetic_step = SimpleNamespace(
            observation=step.observation,
            reward=step.reward,
            done=step.done,
            info=info
        )

        expected = self.inherited.policy(
            synthetic_step.observation,
            synthetic_step.reward,
            synthetic_step.done,
            **synthetic_step.info
        )

        actual = self.reference.predict_from_step(
            synthetic_step
        )

        self.assertEqual(actual, expected)
        self.assertGreater(actual.bolus, 0.0)

    def test_context_whitelist(self):
        step = self.env.last_step

        with patch.object(
            self.reference._controller,
            "policy"
        ) as policy:

            self.reference.predict_from_step(step)

            policy.assert_called_once_with(
                step.observation,
                step.reward,
                step.done,
                patient_name=step.info["patient_name"],
                sample_time=step.info["sample_time"],
                meal=step.info["meal"]
            )

    def test_missing_context_rejected(self):
        step = self.env.last_step

        for key in [
            "patient_name",
            "sample_time",
            "meal"
        ]:
            with self.subTest(key=key):
                info = dict(step.info)
                del info[key]

                incomplete_step = SimpleNamespace(
                    observation=step.observation,
                    reward=step.reward,
                    done=step.done,
                    info=info
                )

                with self.assertRaises(KeyError):
                    self.reference.predict_from_step(
                        incomplete_step
                    )

    def test_meal_temporal_alignment(self):
        previous_step = self.env.last_step

        with patch.object(
            self.reference,
            "predict",
            wraps=self.reference.predict
        ) as predict:

            action = self.reference.predict_from_step(
                previous_step
            )

            self.assertEqual(
                predict.call_args.kwargs["meal"],
                previous_step.info["meal"]
            )

            _, _, terminated, truncated, info = (
                self.env.step_native(action)
            )

            self.assertFalse(terminated or truncated)

            current_step = self.env.last_step

            self.reference.predict_from_step(
                current_step
            )

            self.assertEqual(
                predict.call_args.kwargs["meal"],
                info["meal"]
            )

            self.assertEqual(
                current_step.info["meal"],
                info["meal"]
            )

    def test_pump_accounting(self):
        step = self.env.last_step

        info = dict(step.info)
        info["meal"] = 1.0

        synthetic_step = SimpleNamespace(
            observation=step.observation,
            reward=step.reward,
            done=step.done,
            info=info
        )

        action = self.reference.predict_from_step(
            synthetic_step
        )

        _, _, _, _, result = self.env.step_native(
            action
        )

        self.assertEqual(
            result["requested_basal"],
            action.basal
        )

        self.assertEqual(
            result["requested_bolus"],
            action.bolus
        )

        expected = (
            result["applied_basal"]
            + result["applied_bolus"]
        )

        self.assertAlmostEqual(
            result["applied_insulin_rate"],
            expected,
            places=10
        )

    def rollout(self, use_adapter, max_steps):
        self.env.reset(
            seed=42,
            options=self.options
        )

        self.reference.reset()
        self.inherited.reset()

        trajectory = []

        for _ in range(max_steps):
            step = self.env.last_step

            if use_adapter:
                action = self.reference.predict_from_step(
                    step
                )
            else:
                action = self.inherited.policy(
                    step.observation,
                    step.reward,
                    step.done,
                    **step.info
                )

            obs, reward, terminated, truncated, info = (
                self.env.step_native(action)
            )

            trajectory.append((
                info["elapsed_minutes"],
                info["pre_action_cgm"],
                float(obs[0]),
                info["bg"],
                info["meal"],
                float(action.basal),
                float(action.bolus),
                info["applied_basal"],
                info["applied_bolus"],
                info["applied_insulin_rate"],
                reward,
                terminated,
                truncated
            ))

            if terminated or truncated:
                break

        return trajectory

    def test_native_execution_equivalence(self):
        inherited_trajectory = self.rollout(
            use_adapter=False,
            max_steps=480
        )

        adapter_trajectory = self.rollout(
            use_adapter=True,
            max_steps=480
        )

        self.assertGreater(
            len(inherited_trajectory),
            0
        )

        self.assertEqual(
            inherited_trajectory,
            adapter_trajectory
        )

    def test_deterministic_replay(self):
        first = self.rollout(
            use_adapter=True,
            max_steps=20
        )

        second = self.rollout(
            use_adapter=True,
            max_steps=20
        )

        self.assertGreater(len(first), 0)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
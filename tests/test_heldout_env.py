import json
import unittest
from pathlib import Path
from unittest.mock import patch

from src.envs.heldout_env import HeldOutGlucoseEnv
from src.envs.simglucose_env import GlucoseControlEnv

ROOT=Path(__file__).resolve().parents[1]


class TestHeldOutEnvironment(unittest.TestCase):
    def setUp(self):
        self.config=json.loads((ROOT/'configs/exp_1_environment.json').read_text(encoding='utf-8'))
        self.config['partition']='test'

    def test_development_guard(self):
        with self.assertRaises(ValueError): GlucoseControlEnv(self.config)

    def test_heldout_only(self):
        for part in ('train','validation'):
            with self.assertRaises(ValueError): HeldOutGlucoseEnv(dict(self.config,partition=part))

    def test_membership_and_explicit_reset(self):
        env=HeldOutGlucoseEnv(self.config)
        try:
            self.assertEqual(len(env.patients),22)
            self.assertIn('adult#003',env.patients)
            self.assertNotIn('adult#004',env.patients)
            self.assertNotIn('adult#001',env.patients)
            for options in (None,{},dict(patient_name='adult#003'),dict(episode_seed=300000),
                            dict(patient_name='adult#001',episode_seed=300000),
                            dict(patient_name='adult#004',episode_seed=300000),
                            dict(patient_name='adult#003',episode_seed=100000),
                            dict(patient_name='adult#003',episode_seed=200000)):
                with self.subTest(options=options):
                    with self.assertRaises(ValueError): env.reset(seed=42,options=options)
            self.assertIsNone(env.sim)
            with self.assertRaises(RuntimeError): env.step([0.0])
        finally: env.close()

    def test_valid_test_seed_reaches_patient_factory_without_simulation(self):
        env=HeldOutGlucoseEnv(self.config)
        try:
            with patch('src.envs.simglucose_env.T1DPatient.withName',side_effect=RuntimeError('mock factory')) as factory:
                with self.assertRaisesRegex(RuntimeError,'mock factory'):
                    env.reset(seed=42,options=dict(patient_name='adult#003',episode_seed=300000))
                factory.assert_called_once()
            self.assertIsNone(env.sim)
        finally: env.close()


if __name__=='__main__': unittest.main()

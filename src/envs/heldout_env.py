"""Evaluation-only partition adapter; no changes to simulator dynamics."""
from src.envs.simglucose_env import GlucoseControlEnv


class HeldOutGlucoseEnv(GlucoseControlEnv):
    @staticmethod
    def _partition_patients(manifest, partition):
        if partition != 'test':
            raise ValueError('Held-out evaluation requires test partition')
        cohorts = manifest['test']
        if set(cohorts) != {'adult', 'adolescent', 'child'}:
            raise ValueError('Unexpected held-out cohort labels')
        patients = tuple(p for c in ('adult', 'adolescent', 'child') for p in cohorts[c])
        if len(patients) != len(set(patients)):
            raise ValueError('Duplicate held-out patient')
        if set(patients) & (set(manifest['train']) | set(manifest['validation'])):
            raise ValueError('Overlapping patient partitions')
        return patients

    def reset(self, *, seed=None, options=None):
        if options is None or options.get('patient_name') is None or options.get('episode_seed') is None:
            raise ValueError('Explicit held-out patient and scenario required')
        return super().reset(seed=seed, options=options)

    def step(self, action):
        raise RuntimeError('Held-out environment supports native evaluation only')

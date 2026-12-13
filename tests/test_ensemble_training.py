import unittest
from scripts.train_ensemble import make_jobs, member_config


class TestEnsembleTraining(unittest.TestCase):
    def test_default_design(self):
        jobs = make_jobs()
        self.assertEqual(len(jobs), 25)
        self.assertEqual([j['seed'] for j in jobs], list(range(1001, 1026)))
        self.assertEqual(len({j['config'] for j in jobs}), 25)
        self.assertEqual(len({j['output_directory'] for j in jobs}), 25)

    def test_disjoint_ensembles(self):
        jobs = make_jobs()
        groups = {j['ensemble_id'] for j in jobs}
        self.assertEqual(len(groups), 5)
        for group in groups:
            members = [j for j in jobs if j['ensemble_id'] == group]
            self.assertEqual(len(members), 5)
            self.assertEqual([j['member_id'] for j in members if j['single_policy_baseline']], ['M01'])

    def test_development_seed_rejected(self):
        with self.assertRaises(ValueError):
            make_jobs(1, 2, 100)

    def test_invalid_design(self):
        for values in [(0, 5, 1001), (5, 1, 1001), (5, 5, -1), (True, 5, 1001)]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                make_jobs(*values)

    def test_member_configs_only_vary_by_identity(self):
        master = {'training': {'total_timesteps': 250000, 'ppo': {'gamma': 0.99}},
                  'environment_config': 'configs/exp_1_environment.json',
                  'validation': {'partition': 'validation'}}
        configs = [member_config(master, j) for j in make_jobs()]
        for config in configs:
            self.assertEqual(config['experiment_id'], 'EXP-1')
            self.assertEqual(config['environment_overrides'], {})
            config.pop('run_name')
            config.pop('output_directory')
            config['training'].pop('seed')
        self.assertTrue(all(c == configs[0] for c in configs))
        self.assertNotIn('seed', master['training'])


if __name__ == '__main__':
    unittest.main()

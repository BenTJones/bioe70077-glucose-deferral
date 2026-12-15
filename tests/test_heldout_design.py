import unittest
from scripts.evaluate_heldout import (ENSEMBLES, PATIENTS, SEEDS, make_jobs,
                                      random_seed, match_keys, episode_audit)


class TestHeldOutDesign(unittest.TestCase):
    def test_job_coverage(self):
        candidates=[]
        for i,e in enumerate(ENSEMBLES):
            for kind,n in [('disagreement',3),('random',3),('observable_risk',3 if i in (0,4) else 4)]:
                for j in range(n):
                    candidates.append(dict(ensemble_id=e,gate_type=kind,candidate_id=f'{kind}_{j}',parameter=0.1))
        jobs=make_jobs(candidates)
        self.assertEqual(len(jobs),59)
        self.assertEqual(len(jobs)*len(PATIENTS)*len(SEEDS),12980)
        self.assertEqual(sum(j['controller']=='D' for j in jobs),1)
        self.assertEqual(sum(j['controller']=='A' for j in jobs),5)

    def test_random_seed_assignment(self):
        seeds=[random_seed(e,p,s) for e in ENSEMBLES for p in PATIENTS for s in SEEDS]
        self.assertEqual(len(set(seeds)),1100)
        self.assertEqual(seeds[0],random_seed(ENSEMBLES[0],PATIENTS[0],SEEDS[0]))

    def test_pair_coverage(self):
        records=[dict(patient_name=p,episode_seed=s) for p in PATIENTS for s in SEEDS]
        match_keys(records,PATIENTS,SEEDS)
        with self.assertRaises(ValueError): match_keys(records[:-1]+[records[0]],PATIENTS,SEEDS)
        with self.assertRaises(ValueError): match_keys(records[:-1],PATIENTS,SEEDS)

    def test_early_termination_accounting(self):
        patient=PATIENTS[0]; scenario=SEEDS[0]
        metrics=dict(patient_name=patient,episode_seed=scenario,completed_steps=2,terminated=True,truncated=False,
                     deferral_count=1,action_changed_count=0)
        for k in ('tir_pct','tbr_70_pct','tbr_54_pct','tar_180_pct','tar_250_pct','completion_pct',
                  'tbr_70_lower_pct','tbr_70_upper_pct','tir_lower_pct','tir_upper_pct'):
            metrics[k]=0.0
        rows=[dict(patient_name=patient,episode_seed=scenario,elapsed_minutes=3*(i+1),deferred=i==0,action_changed=False) for i in range(2)]
        episode_audit(metrics,rows,dict(controller='C'),patient,scenario)
        with self.assertRaises(ValueError): episode_audit(metrics,rows,dict(controller='B'),patient,scenario)
        rows[1]['action_changed']=True
        with self.assertRaises(ValueError): episode_audit(metrics,rows,dict(controller='C'),patient,scenario)


if __name__=='__main__': unittest.main()

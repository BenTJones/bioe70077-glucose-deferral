import math
import unittest
from scripts.calibrate_gates import (
    ENSEMBLES, TARGETS, make_candidates, nearest_rate, gate_seed, select_operating_points,
)


def rows():
    out=[]
    for e in ENSEMBLES:
        for target in TARGETS:
            out.append(dict(ensemble_id=e,gate_type='disagreement',target_rate_pct=target,
                threshold=1-target/100,ungated_exceedance_pct=target,score_max=1))
            out.append(dict(ensemble_id=e,gate_type='observable_risk',target_rate_pct=target,
                threshold=-39 if target<20 else -50,ungated_exceedance_pct=0 if target<20 else 20,score_max=-39))
    return out


class TestGateCalibration(unittest.TestCase):
    def test_duplicate_thresholds_and_bracket(self):
        candidates=make_candidates(rows())
        self.assertEqual(len(candidates),45)
        risk=[r for r in candidates if r['ensemble_id']=='E01' and r['gate_type']=='observable_risk']
        self.assertEqual(len(risk),3)
        self.assertEqual(risk[0]['nominal_targets_pct'],[5,10])
        self.assertEqual(risk[-1]['parameter'],math.nextafter(-39,-math.inf))
        self.assertTrue(-39>risk[-1]['parameter'])

    def test_bad_candidate_coverage(self):
        with self.assertRaises(ValueError):
            make_candidates(rows()[:-1])

    def test_rate_tie_prefers_lower(self):
        self.assertEqual(nearest_rate([dict(candidate_id='a',deferral_rate_pct=12),
            dict(candidate_id='b',deferral_rate_pct=8)],10)['candidate_id'],'b')

    def test_random_seeds_reproducible_and_distinct(self):
        first=gate_seed(9101,'E01','adult#004',200000)
        self.assertEqual(first,gate_seed(9101,'E01','adult#004',200000))
        self.assertNotEqual(first,gate_seed(9101,'E02','adult#004',200000))
        self.assertNotEqual(first,gate_seed(9101,'E01','adult#005',200000))
        self.assertNotEqual(first,gate_seed(9101,'E01','adult#004',200001))

    def test_selection_ignores_outcomes(self):
        s=[]
        for e in ENSEMBLES:
            for kind in ('disagreement','random','observable_risk'):
                for rate in (4,11,19):
                    s.append(dict(ensemble_id=e,gate_type=kind,candidate_id=f'{kind}_{rate}',parameter=rate/100,
                        deferral_rate_pct=rate,tbr_70_pct=100 if rate==11 else 0))
        result=select_operating_points(s)
        self.assertEqual(len(result),45)
        primary=[r for r in result if r['target_rate_pct']==10]
        self.assertTrue(all(r['validation_rate_pct']==11 for r in primary))
        self.assertTrue(all(r['rate_match_met'] for r in primary))

    def test_invalid_rate(self):
        with self.assertRaises(ValueError):
            nearest_rate([dict(candidate_id='a',deferral_rate_pct=float('nan'))],10)


if __name__=='__main__':
    unittest.main()

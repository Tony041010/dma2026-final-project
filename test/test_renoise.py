import unittest
import numpy as np
from continuous_constraints.angle_metrics import sliced_w1
from continuous_constraints.angle_study import AngleConfig, gaussian4
from continuous_constraints.constraints import angle_constraints
from continuous_constraints.flower import endpoint_sampler, uncertainty
from continuous_constraints.oracle import GaussianOracle
from continuous_constraints.renoise import FACTORS, BACKENDS, factorial, refresh_intervals
from continuous_constraints.sampling import reinterpolate, split_project
from continuous_constraints.split_repair import TwoPlaneCorrection


class RenoiseTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(1).normal(size=(19, 4))
        _, self.c, self.f = angle_constraints(5., np.array([2., 2.]))
        self.v = GaussianOracle(gaussian4(.9))

    def cells(self, secondary=False):
        def split(x, batch, cost):
            return split_project(x, self.f, 8, batch, cost)
        return factorial(self.v, self.x, AngleConfig(steps=4, batch=7), self.c, split,
                         TwoPlaneCorrection(self.f), np.random.default_rng, secondary)

    def test_all_cells_pairing_and_costs(self):
        results, settings, pairs = self.cells()
        self.assertEqual(len(results), 12)
        for left, right in pairs:
            np.testing.assert_allclose(results[left].samples, results[right].samples, atol=1e-11)
        for key, r in results.items():
            cfg = settings[key]
            self.assertEqual(r.cost.normal_draws, self.x.size*4*(cfg['endpoint_noise']+cfg['refresh']))
            self.assertEqual(r.cost.projection_calls, 12*dict(joint=1, split8=16, accelerated=4)[cfg['projector']])
            self.assertEqual(r.cost.oracle_examples, 4*len(self.x))
        for name, families in [('joint', None), ('split8', self.f)]:
            base = reinterpolate(self.v, self.x, 4, 7, self.c, families=families, sweeps=8)
            np.testing.assert_array_equal(results['fixed-'+name].samples, base.samples)

    def test_independent_manual_recursion(self):
        results, settings, _ = self.cells()
        for f in FACTORS:
            key = f+'-joint'
            eta, eps = np.random.default_rng(4), np.random.default_rng(5)
            x = self.x.copy()
            for i in range(4):
                d = self.v.endpoint(x, i/4)
                if settings[key]['endpoint_noise']:
                    d += uncertainty(i/4)*eta.normal(size=x.shape)
                xi = eps.normal(size=x.shape) if settings[key]['refresh'] else self.x
                s = (i+1)/4
                x = (1-s)*xi + s*self.c.project(d)
                np.testing.assert_allclose(results[key].trace['state'][i], x[:8], atol=1e-12)

    def test_same_time_and_advance(self):
        results, _, pairs = self.cells(True)
        self.assertEqual(len(results), 24)
        self.assertEqual(len(pairs), 8)
        r = results['fresh-joint-32x2']
        self.assertEqual(r.cost.oracle_examples, 64*len(self.x))
        np.testing.assert_array_equal(r.trace['query_time'], np.repeat(np.arange(32)/32, 2))
        np.testing.assert_array_equal(r.trace['time'], (np.arange(1, 65)//2)/32)
        self.assertLess(self.c.distance(r.samples).max(), 1e-10)
        with self.assertRaises(ValueError):
            endpoint_sampler(self.v, self.x, 4, 7, self.c, None, None, repeats=0)

    def test_bootstrap_matches_empirical_distance(self):
        cells = {k: v.samples for k, v in self.cells()[0].items()}
        ref = np.random.default_rng(5).normal(size=(38, 4))
        ci = refresh_intervals(cells, ref, 1, 7)['refresh_delta_free_sliced_w1']
        ix = np.random.default_rng(7).integers(19, size=19)
        for backend in BACKENDS:
            a,b,c,d = [sliced_w1(cells[f+'-'+backend][ix,2:], ref[:,2:]) for f in FACTORS]
            np.testing.assert_allclose(ci[backend]['interaction'], (d-b)-(c-a), atol=1e-12)

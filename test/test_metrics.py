import unittest
import numpy as np
from continuous_constraints.constraints import Affine
from continuous_constraints.metrics import wasserstein1,energy1,summarize,paired_intervals


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.c = Affine(np.array([[1.,0.]]),np.array([2.]))
        self.x = np.array([[2.,-1.],[2.,0.],[2.,1.]])
        self.mean = np.array([2.,0.])
        self.cov = np.diag([0.,1.])

    def test_distances_unequal_sizes_and_energy(self):
        self.assertAlmostEqual(wasserstein1(np.array([0.,2.]),np.array([1.])),1.)
        self.assertAlmostEqual(wasserstein1(np.array([0.]),np.array([1.,1.,3.])),5/3)
        self.assertEqual(wasserstein1(self.x[:,1],self.x[:,1]),0.)
        x,y = np.array([-1.,0.,3.]),np.array([2.,4.])
        direct = 2*np.abs(x[:,None]-y).mean()-np.abs(x[:,None]-x).mean()-np.abs(y[:,None]-y).mean()
        self.assertAlmostEqual(energy1(x,y),direct)
        with self.assertRaises(ValueError):
            wasserstein1(np.array([np.nan]),y)

    def test_all_attempt_failure_population_and_ambient(self):
        x = self.x.copy()
        x[0,0] = np.nan
        x[1,0] = 4.
        s = summarize(x,self.x,self.c,self.mean,self.cov,1e-10)
        self.assertEqual(s['attempts'],3)
        self.assertEqual(s['finite'],2)
        self.assertEqual(s['feasible_count'],1)
        self.assertEqual(s['feasible_fraction_all_attempts'],1/3)
        self.assertGreater(s['ambient_sliced_w1'],0)
        bad = summarize(np.full_like(x,np.nan),self.x,self.c,self.mean,self.cov,1e-10)
        self.assertIsNone(bad['free_w1'])
        self.assertEqual(bad['nonfinite'],3)

    def test_paired_bootstrap_identity(self):
        result = paired_intervals({'M0':self.x,'M1':self.x.copy()},self.x,self.c,np.random.default_rng(2),12)
        self.assertEqual(result['intervals_95_percent']['M0_minus_M1_free_W1'],[0.,0.])
        bad = self.x.copy()
        bad[0] = np.nan
        result = paired_intervals({'M0':bad,'M1':self.x},self.x,self.c,np.random.default_rng(2),12)
        self.assertIn('undefined',result['status'])

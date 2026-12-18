import unittest
import numpy as np
from continuous_constraints.accounting import Cost
from continuous_constraints.angle_metrics import sliced_w1
from continuous_constraints.angle_budget import finite_map, sorted_free, free_distance, passes, sample
from continuous_constraints.constraints import angle_constraints
from continuous_constraints.sampling import split_project
from continuous_constraints.angle_study import gaussian4
from continuous_constraints.oracle import GaussianOracle


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).normal(size=(16,4))
        self.target = np.array([1.,-1.])

    def test_power_equals_ordered_sweeps(self):
        for theta in (5,10,35,60,90):
            _,_,fam = angle_constraints(theta,self.target)
            for k in (1,8,10,80,500,3000):
                z = finite_map(theta,self.target,k)(self.x,len(self.x),Cost())
                y = split_project(self.x,fam,k,len(self.x),Cost())
                np.testing.assert_allclose(y,z,rtol=0,atol=2e-12)

    def test_full_sampler(self):
        model = GaussianOracle(gaussian4(.9))
        _,c,fam = angle_constraints(10,self.target)
        for mode in ('fixed','both'):
            literal = lambda x,b,cost: split_project(x,fam,40,b,cost)
            y = sample(model,self.x,12,mode,8,c,literal)
            z = sample(model,self.x,12,mode,8,c,finite_map(10,self.target,40))
            np.testing.assert_allclose(y.samples,z.samples,rtol=0,atol=1e-12)
            self.assertEqual(y.cost.sweeps,320)
            self.assertEqual(z.cost.sweeps,0)
            self.assertEqual(z.cost.projection_calls,8)

    def test_direct_and_reference_sw1(self):
        for n in (16,80):
            y = np.random.default_rng(45).normal(size=(n,4))
            self.assertAlmostEqual(free_distance(self.x,sorted_free(y)),
                                    sliced_w1(self.x[:,2:],y[:,2:]),places=13)

    def test_both_feasibility_checks(self):
        cfg = dict(close=.01)
        record = dict(direct=.01,feasible=1.,supplied=1.)
        self.assertTrue(passes(record,cfg))
        for key,val in [('direct',None),('direct',.0101),('supplied',.99),('feasible',.99)]:
            self.assertFalse(passes({**record,key:val},cfg))

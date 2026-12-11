import unittest
import numpy as np
from continuous_constraints.constraints import Affine,angle_constraints
from continuous_constraints.accounting import Cost
from continuous_constraints.split_repair import TwoPlaneCorrection
from continuous_constraints.sampling import reinterpolate,split_project
from continuous_constraints.flower import flower
from continuous_constraints.oracle import GaussianOracle
from continuous_constraints.angle_study import gaussian4


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.x=np.random.default_rng(23).normal(size=(41,4))

    def test_acceleration_arbitrary_planes_and_rescaling(self):
        rng=np.random.default_rng(4)
        rotation=np.linalg.qr(rng.normal(size=(4,4)))[0]
        for angle in [90.,45.,15.,5.,1.]:
            _,c,f=angle_constraints(angle,np.array([2.,-1.]))
            c=Affine(c.A@rotation,c.b)
            families=tuple(Affine(c.A[i:i+1]*s,c.b[i:i+1]*s) for i,s in enumerate([3.,-.4]))
            repair=TwoPlaneCorrection(families)
            cost=Cost()
            z=repair(self.x,13,cost)
            np.testing.assert_allclose(z,c.project(self.x),atol=2e-11)
            np.testing.assert_allclose(c.project(z),z,atol=2e-11)
            self.assertEqual(cost.sweeps,2)
            self.assertEqual(cost.family_projection_calls,16)
            self.assertEqual(cost.extrapolation_examples,41)

    def test_adaptive_bound_caps_and_limit(self):
        canonical,c,f=angle_constraints(5.,np.array([2.,2.]))
        repair=TwoPlaneCorrection(f,mode='adaptive',max_sweeps=8)
        cost=Cost()
        z=repair(self.x,13,cost)
        self.assertGreater(cost.exhausted_projection_examples,0)
        self.assertTrue(np.all(repair.residual_bound(z,Cost())>=canonical.distance(z)-1e-12))
        converged=TwoPlaneCorrection(f,mode='adaptive',max_sweeps=4096,tolerance=1e-9)
        cost=Cost()
        z=converged(self.x,41,cost)
        self.assertEqual(cost.exhausted_projection_examples,0)
        np.testing.assert_allclose(z,c.project(self.x),atol=1e-9)

    def test_sampler_equivalence_and_uncertainty(self):
        _,c,f=angle_constraints(5.,np.array([2.,2.]))
        repair=TwoPlaneCorrection(f)
        oracle=GaussianOracle(gaussian4(.9))
        a=reinterpolate(oracle,self.x,16,13,c)
        b=reinterpolate(oracle,self.x,16,13,c,correction=repair)
        np.testing.assert_allclose(a.samples,b.samples,atol=1e-10)
        def sample(correction):
            return flower(oracle,self.x,16,13,c,np.random.default_rng(3),np.random.default_rng(5),correction=correction)
        a,b=sample(None),sample(repair)
        np.testing.assert_allclose(a.samples,b.samples,atol=1e-10)
        self.assertEqual(a.cost.normal_draws,b.cost.normal_draws)
        self.assertEqual(b.cost.extrapolation_calls,16)
        self.assertEqual(b.cost.sweeps,32)

    def test_invalid_and_failure_retention(self):
        _,c,f=angle_constraints(5.,np.array([2.,2.]))
        for families in [(f[0],f[0]),(c,f[0])]:
            with self.assertRaises(ValueError): TwoPlaneCorrection(families)
        x=self.x.copy();x[0]=np.nan
        z=TwoPlaneCorrection(f)(x,13,Cost())
        self.assertTrue(np.isnan(z[0]).all())
        self.assertTrue(np.isfinite(z[1:]).all())
        z=TwoPlaneCorrection(f,mode='adaptive',max_sweeps=2)(x,13,Cost())
        self.assertTrue(np.isnan(z[0]).all())

    def test_contraction_and_normal_to_tangent_formula(self):
        for rho in [0.,.5,.9]:
            data=gaussian4(rho)
            oracle=GaussianOracle(data)
            t=.4
            delta=np.zeros_like(self.x);delta[:,:2]=self.x[:,:2]
            observed=oracle.endpoint(self.x+delta,t)[:,2:]-oracle.endpoint(self.x,t)[:,2:]
            a=(1-t)**2
            coupling=t*rho*a/((a+t*t)**2-(t*t*rho)**2)
            np.testing.assert_allclose(observed,coupling*delta[:,:2],atol=1e-14)
        _,c,f=angle_constraints(5.,np.array([2.,2.]))
        p=c.project(self.x)
        z=split_project(self.x,f,1,41,Cost())
        w=split_project(z,f,1,41,Cost())
        np.testing.assert_allclose(w-p,np.cos(np.deg2rad(5.))**2*(z-p),atol=1e-14)

    def test_paired_intervals_named_baseline(self):
        from continuous_constraints.angle_metrics import paired_angle_intervals
        rows=paired_angle_intervals({'M3-base':self.x,'split':self.x.copy()},self.x,4,7,baseline='split')
        self.assertEqual(rows['baseline'],'split')
        np.testing.assert_array_equal(rows['free_sliced_w1_difference_95']['M3-base'],[0.,0.])

import math
import unittest
import numpy as np
from continuous_constraints.constraints import Affine
from continuous_constraints.gaussian import Gaussian
from continuous_constraints.oracle import GaussianOracle
from continuous_constraints.sampling import ode, terminal, reinterpolate


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.source = np.random.default_rng(10).normal(size=(17,2))
        self.data = Gaussian(np.zeros(2),np.array([[1.,.9],[.9,1.]]))
        self.oracle = GaussianOracle(self.data)
        self.c = Affine(np.array([[1.,0.]]),np.array([2.]))

    def test_ode_refines_to_exact_flow_map(self):
        target = self.data.from_source(self.source)
        errors = [np.linalg.norm(ode(self.oracle,self.source,n,6).samples-target) for n in [16,32,64,128]]
        self.assertTrue(all(b<a for a,b in zip(errors,errors[1:])))
        self.assertLess(errors[-1],errors[0]/6)

    def test_m1_reuses_completed_m0_and_preserves_tangent(self):
        raw = ode(self.oracle,self.source,8,6,self.c)
        backup = raw.samples.copy()
        result = terminal(raw.samples,self.c,6)
        np.testing.assert_array_equal(raw.samples,backup)
        np.testing.assert_array_equal(result.samples[:,1],raw.samples[:,1])
        self.assertEqual(result.cost.oracle_calls,0)
        self.assertEqual(result.cost.projection_calls,3)

    def test_method_semantics_and_one_step(self):
        one = reinterpolate(self.oracle,self.source,1,6,self.c)
        np.testing.assert_allclose(one.samples,np.tile([2.,0.],(17,1)))
        plain = ode(self.oracle,self.source,8,6).samples
        identity = reinterpolate(self.oracle,self.source,8,6,None).samples
        self.assertGreater(np.linalg.norm(plain-identity),.01)
        constrained = reinterpolate(self.oracle,self.source,8,6,self.c)
        np.testing.assert_allclose(self.c.residual(constrained.samples),0,atol=1e-14)
        np.testing.assert_array_equal(constrained.trace['indices'],np.arange(8))

    def test_batch_invariance_cost_and_dtype(self):
        a = ode(self.oracle,self.source,5,6)
        b = ode(self.oracle,self.source,5,17)
        np.testing.assert_allclose(a.samples,b.samples,atol=1e-14)
        self.assertEqual(a.cost.oracle_calls,5*math.ceil(17/6))
        self.assertEqual(a.cost.oracle_examples,5*17)
        self.assertEqual(a.cost.oracle_linear_solves,a.cost.oracle_calls)
        self.assertGreater(a.cost.wall_seconds,0)

    def test_failed_solves_and_nonfinite_are_retained(self):
        class Broken:
            def velocity(self,x,t):
                raise np.linalg.LinAlgError('test failure')
        result = ode(Broken(),self.source,2,6,self.c)
        self.assertEqual(result.samples.shape,self.source.shape)
        self.assertTrue(np.isnan(result.samples).all())
        self.assertEqual(result.cost.failed_solves,6)
        self.assertEqual(result.trace['nonfinite'][-1],17)
        x = self.source.copy()
        x[0,0] = np.nan
        result = reinterpolate(self.oracle,x,2,6,self.c)
        self.assertTrue(np.isnan(result.samples[0]).all())
        self.assertTrue(np.isfinite(result.samples[1:]).all())

    def test_invalid_inputs(self):
        for steps,batch in [(0,1),(1,0)]:
            with self.assertRaises(ValueError):
                ode(self.oracle,self.source,steps,batch)

import unittest
import numpy as np
from continuous_constraints.constraints import Affine
from continuous_constraints.flower import flower, noisy_local, uncertainty
from continuous_constraints.gaussian import Gaussian
from continuous_constraints.oracle import GaussianOracle


class FlowerTests(unittest.TestCase):
    def setUp(self):
        self.source = np.random.default_rng(6).normal(size=(19,3))
        self.c = Affine(np.array([[1.,2.,-.5]]),np.array([.8]))
        self.oracle = GaussianOracle(Gaussian(np.zeros(3),np.eye(3)))

    def sample(self,batch=7):
        return flower(self.oracle,self.source,5,batch,self.c,np.random.default_rng(11),np.random.default_rng(12))

    def test_positive_noise_limit_mean_covariance(self):
        d = self.source
        t = .37
        errors = []
        for sigma in [.1,.01,.001]:
            mean,cov = noisy_local(d,self.c,t,sigma)
            errors.append(np.linalg.norm(mean-self.c.project(d))+np.linalg.norm(cov-uncertainty(t)**2*self.c.null_projector))
            precision = np.eye(3)/uncertainty(t)**2 + self.c.A.T@self.c.A/sigma**2
            np.testing.assert_allclose(cov,np.linalg.solve(precision,np.eye(3)),rtol=1e-8,atol=1e-10)
            self.assertGreaterEqual(np.linalg.eigvalsh(cov).min(),-1e-12)
        self.assertLess(errors[-1],errors[0]/1000)
        # Independent textbook Gaussian conditioning in the scalar-observation case.
        sigma = .2
        mean,cov = noisy_local(d,self.c,t,sigma)
        gain = uncertainty(t)**2*self.c.A.T/(sigma**2+uncertainty(t)**2*float((self.c.A@self.c.A.T)[0,0]))
        np.testing.assert_allclose(mean,d+(self.c.b-d@self.c.A.T)@gain.T)

    def test_feasibility_reproducibility_batching_and_counts(self):
        a,b = self.sample(),self.sample(19)
        np.testing.assert_allclose(a.samples,b.samples,atol=2e-14)
        np.testing.assert_allclose(self.c.residual(a.samples),0,atol=1e-14)
        z = a.trace['corrected_endpoint']
        np.testing.assert_allclose(self.c.residual(z.reshape(-1,3)),0,atol=1e-14)
        self.assertEqual(a.cost.normal_draws,2*5*self.source.size)
        self.assertEqual(a.cost.oracle_examples,5*len(self.source))
        self.assertEqual(a.cost.projection_calls,15)
        self.assertGreater(np.linalg.norm(a.trace['state'][0]-a.trace['corrected_endpoint'][0]),.1)

    def test_one_step_keeps_tangent_uncertainty(self):
        x = np.zeros((10000,3))
        result = flower(self.oracle,x,1,10000,self.c,np.random.default_rng(1),np.random.default_rng(2))
        free = self.c.free(result.samples)
        np.testing.assert_allclose(np.cov(free.T),np.eye(2),atol=.04)
        np.testing.assert_allclose(free.mean(axis=0),0,atol=.025)

    def test_float32(self):
        source = self.source.astype('float32')
        c = Affine(self.c.A.astype('float32'),self.c.b.astype('float32'))
        oracle = GaussianOracle(Gaussian(np.zeros(3,dtype='float32'),np.eye(3,dtype='float32')))
        result = flower(oracle,source,3,7,c,np.random.default_rng(1),np.random.default_rng(2))
        self.assertEqual(result.samples.dtype,np.dtype('float32'))
        np.testing.assert_allclose(c.residual(result.samples),0,atol=1e-6)

    def test_invalid_uncertainty_or_stream(self):
        for t in [-.1,1.]:
            with self.assertRaises(ValueError):
                uncertainty(t)
        with self.assertRaises(ValueError):
            noisy_local(self.source,self.c,.5,0.)
        rng = np.random.default_rng(1)
        with self.assertRaises(ValueError):
            flower(self.oracle,self.source,2,5,self.c,rng,rng)

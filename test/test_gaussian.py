import unittest
import numpy as np
from continuous_constraints.constraints import Affine
from continuous_constraints.gaussian import Gaussian, psd_root


class GaussianTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(123)
        self.data = Gaussian(np.zeros(2),np.array([[1.,.9],[.9,1.]]))
        self.c = Affine(np.array([[1.,0.]]),np.array([2.]))

    def test_conditional_moments_and_support(self):
        mean,cov = self.data.conditional(self.c)
        np.testing.assert_allclose(mean,[2.,1.8])
        np.testing.assert_allclose(cov,[[0,0],[0,.19]],atol=1e-14)
        x = self.data.conditional_draw(self.c,self.rng,12000)
        np.testing.assert_allclose(x[:,0],2.,atol=1e-13)
        self.assertAlmostEqual(x[:,1].mean(),1.8,delta=.015)
        self.assertAlmostEqual(x[:,1].var(),.19,delta=.009)
        np.testing.assert_allclose(self.c.A@cov,0,atol=1e-14)

    def test_matheron_versus_euclidean(self):
        x = self.data.draw(self.rng,16000)
        r1 = self.data.matheron(x,self.c)
        projected = self.c.project(x)
        np.testing.assert_allclose(r1[:,0],2,atol=1e-13)
        self.assertAlmostEqual(r1[:,1].mean(),1.8,delta=.02)
        self.assertAlmostEqual(r1[:,1].var(),.19,delta=.01)
        self.assertAlmostEqual(projected[:,1].mean(),0,delta=.025)
        self.assertAlmostEqual(projected[:,1].var(),1,delta=.035)

    def test_independent_control(self):
        data = Gaussian(np.zeros(2),np.eye(2))
        x = data.draw(self.rng,100)
        np.testing.assert_allclose(self.c.project(x),data.matheron(x,self.c))

    def test_oblique_conditional(self):
        c = Affine(np.array([[1.,2.]]),np.array([-.3]))
        x = self.data.conditional_draw(c,self.rng,1000)
        np.testing.assert_allclose(c.residual(x),0,atol=1e-13)
        mean,cov = self.data.conditional(c)
        np.testing.assert_allclose(c.A@mean,c.b,atol=1e-13)
        np.testing.assert_allclose(c.A@cov,0,atol=1e-13)

    def test_invalid_covariance_and_root(self):
        for cov in [np.array([[1.,2.],[2.,1.]]),np.zeros((2,2))]:
            with self.assertRaises(np.linalg.LinAlgError):
                Gaussian(np.zeros(2),cov)
        with self.assertRaises(ValueError):
            psd_root(np.diag([1.,-.1]))
        np.testing.assert_allclose(psd_root(np.diag([1.,-1e-16])),np.diag([1.,0.]))

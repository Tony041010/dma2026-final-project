import unittest
import numpy as np
from continuous_constraints.constraints import Affine
from continuous_constraints.gaussian import Gaussian
from continuous_constraints.oracle import GaussianOracle
from continuous_constraints.sampling import ode,reinterpolate
from continuous_constraints.diagnostics import oracle_moments,gaussian_w1


class DiagnosticTests(unittest.TestCase):
    def test_discrete_affine_moment_maps(self):
        source=np.array([[0.,0.],[1.,0.],[0.,1.]])
        oracle=GaussianOracle(Gaussian(np.zeros(2),np.array([[1.,.9],[.9,1.]])))
        c=Affine(np.array([[1.,0.]]),np.array([2.]))
        predicted=oracle_moments(.9,2.,8)
        for key,result in [('M0',ode(oracle,source,8,3)),
                           ('M3-base',reinterpolate(oracle,source,8,3,c)),
                           ('M3-unsteered',reinterpolate(oracle,source,8,3,None))]:
            mean=result.samples[0]
            matrix=(result.samples[1:]-mean).T
            np.testing.assert_allclose(mean,predicted[key]['mean'],atol=1e-13)
            np.testing.assert_allclose(matrix@matrix.T,predicted[key]['covariance'],atol=1e-13)
        self.assertAlmostEqual(oracle_moments(0.,2.,8)['F0']['covariance'][1][1],1.)
        self.assertAlmostEqual(gaussian_w1(0.,1.,2.,1.),2.)
        self.assertAlmostEqual(gaussian_w1(0.,4.,0.,1.),np.sqrt(2/np.pi))

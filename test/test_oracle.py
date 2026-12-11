import unittest
import numpy as np
from continuous_constraints.gaussian import Gaussian
from continuous_constraints.oracle import GaussianOracle


class OracleTests(unittest.TestCase):
    def test_endpoint_velocity_identity_endpoints_and_gaussian_score(self):
        data = Gaussian(np.array([.2,-.4]),np.array([[1.,.8],[.8,2.]]))
        oracle = GaussianOracle(data)
        x = np.random.default_rng(5).normal(size=(11,2))
        for t in [0.,.1,.5,.99,1.-1e-12,1.]:
            d,v = oracle.endpoint(x,t),oracle.velocity(x,t)
            np.testing.assert_allclose(d,x+(1-t)*v,atol=2e-14)
            self.assertTrue(np.isfinite(v).all())
        np.testing.assert_allclose(oracle.endpoint(x,0),np.broadcast_to(data.mean,x.shape))
        np.testing.assert_allclose(oracle.endpoint(x,1),x,atol=2e-14)
        np.testing.assert_allclose(oracle.velocity(x,0),data.mean-x)
        for t in [-.1,1.1]:
            with self.assertRaises(ValueError):
                oracle.velocity(x,t)

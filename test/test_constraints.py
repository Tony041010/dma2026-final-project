import unittest
import numpy as np
from continuous_constraints.constraints import Affine


class ConstraintTests(unittest.TestCase):
    def test_projection_geometry_and_rescaling(self):
        x = np.random.default_rng(2).normal(size=(40,3))
        c = Affine(np.array([[1.,2.,-.5]]),np.array([.7]))
        y = c.project(x)
        np.testing.assert_allclose(c.residual(y),0,atol=2e-15)
        np.testing.assert_allclose(c.project(y),y,atol=1e-15)
        np.testing.assert_allclose(c.free(x),c.free(y),atol=1e-15)
        np.testing.assert_allclose(np.linalg.norm(y-x,axis=1),c.distance(x),atol=1e-15)
        scaled = Affine(3*c.A,3*c.b)
        np.testing.assert_allclose(scaled.project(x),y,atol=2e-15)
        np.testing.assert_allclose(c.A@c.null_projector,0,atol=1e-15)

    def test_invalid_rank_shapes_and_degrees_of_freedom(self):
        for a,b in [(np.zeros((1,2)),np.zeros(1)),(np.eye(2),np.zeros(2)),
                    (np.ones((2,3)),np.zeros(2)),(np.ones((1,2)),np.zeros(2))]:
            with self.assertRaises(ValueError):
                Affine(a,b)

    def test_nonfinite_and_near_degenerate(self):
        with self.assertRaises(ValueError):
            Affine(np.array([[np.nan,0.]]),np.zeros(1))
        c = Affine(np.array([[1.,0.,0.],[1.,1e-6,0.]]),np.zeros(2))
        self.assertGreater(c.condition,1e6)

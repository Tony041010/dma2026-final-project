import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from continuous_constraints.angle_budget import sample
from continuous_constraints.angle_study import gaussian4
from continuous_constraints.constraints import angle_constraints
from continuous_constraints.oracle import GaussianOracle
from continuous_constraints.sensitivity import outward, probe
from continuous_constraints.sensitivity_schedule import allocate, controllers


class SensitivityTests(unittest.TestCase):
    def test_normal_and_paired_oracle(self):
        x = np.random.default_rng(1).normal(size=(8, 4))
        _, c, _ = angle_constraints(15, np.array([2., 2.]))
        v = outward(x, 15)
        np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.)
        np.testing.assert_allclose(v @ c.A[1, :2], 0., atol=1e-15)
        with TemporaryDirectory() as d:
            for rho in (0., .9):
                r = probe(GaussianOracle(gaussian4(rho)), x, 1, 15, 'both', [.01],
                          Path(d)/str(rho))
                s = r['sensitivity'][0]
                self.assertEqual(s[-1], 0.)
                if rho:
                    self.assertGreater(s.max(), .01)
                else:
                    np.testing.assert_allclose(s, 0., atol=1e-12)

    def test_budget_and_paid_feedback(self):
        self.assertEqual(allocate(np.array([4., 1.]), 4, .5), [3, 1])
        with self.assertRaises(ValueError):
            allocate(np.ones(3), 2, .5)
        x = np.random.default_rng(2).normal(size=(8, 4))
        _, c, fam = angle_constraints(15, np.array([2., 2.]))
        curve = dict(angle=15, sensitivity=[np.linspace(0., 1., 64)], error=np.ones(64))
        methods = controllers(curve, 380, c, fam)
        for name in ('s-adaptive', 'error-only', 'offline', 's-only', 'flat-reserve'):
            ctrl = methods[name]
            cost = sample(GaussianOracle(gaussian4(.9)), x, 2, 'fixed', 64, c, ctrl).cost
            self.assertEqual(ctrl.counts[-1], 380)
            self.assertEqual(sum(ctrl.counts), 1920)
            self.assertEqual(cost.family_projection_calls, 3840)
            self.assertEqual(cost.residual_calls, 63 if name in ('s-adaptive', 'error-only') else 0)

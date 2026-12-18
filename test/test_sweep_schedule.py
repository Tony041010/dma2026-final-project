import unittest
import numpy as np

from continuous_constraints.angle_budget import sample
from continuous_constraints.angle_study import gaussian4
from continuous_constraints.constraints import angle_constraints
from continuous_constraints.oracle import GaussianOracle
from continuous_constraints.sweep_schedule import BUDGET, Schedule, choose, plans


class ScheduleTests(unittest.TestCase):
    def test_allocations(self):
        for plan in plans(True).values():
            self.assertEqual(len(plan), 64)
            self.assertEqual(sum(plan), 1920)
            self.assertGreater(min(plan), 0)
        for ratio in (-100, 0, 100):
            left = BUDGET
            for future in reversed(range(64)):
                k = choose(left, future, ratio)
                self.assertTrue(10 <= k <= 50)
                left -= k
            self.assertEqual(left, 0)
        with self.assertRaises(ValueError):
            choose(9, 0, 0)

    def test_independent_oracle_and_cost(self):
        model = GaussianOracle(gaussian4(0.))
        src = np.random.default_rng(7).normal(size=(12, 4))
        _, c, fam = angle_constraints(15, np.array([2., 2.]))
        for mode in ('fixed', 'both'):
            joint = sample(model, src, 77, mode, 64, c, None)
            ctrl = Schedule(c, fam, None)
            out = sample(model, src, 77, mode, 64, c, ctrl)
            np.testing.assert_allclose(out.samples[:, 2:], joint.samples[:, 2:], atol=1e-12)
            self.assertEqual(sum(ctrl.counts), BUDGET)
            self.assertGreater(len(set(ctrl.counts)), 1)
            self.assertEqual(out.cost.projection_linear_solves, 3840)
            self.assertEqual(out.cost.residual_calls, 64)
            self.assertEqual(out.cost.sweep_examples, 1920*12)
            self.assertEqual(out.cost.oracle_calls, 64)

import unittest
import numpy as np

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from continuous_constraints.cifar_operators import Coupled, blocks, pixels
    from continuous_constraints.cifar_cd import TimedPolicy, schedules
    from continuous_constraints.cifar_ppr import Cost


@unittest.skipIf(torch is None, 'requires torch')
class CoupledTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(18)
        self.x = torch.randn(2, 3, 32, 32, dtype=torch.double, generator=rng).repeat_interleave(2, 0)
        self.y = torch.randn(self.x.shape, dtype=torch.double, generator=rng)
        self.mask = (torch.rand(2, 1, 64, 16, generator=rng).argsort(-1)<12).repeat_interleave(2, 0)

    def test_observations(self):
        import torch.nn.functional as f
        c = Coupled(self.x, self.mask, 'C', 1.5, 2)
        torch.testing.assert_close(c.b, f.avg_pool2d(self.x[:, :, 2:, 2:], 4, 4).flatten(2))
        d = Coupled(self.x, self.mask, 'D', 1.5, 2)
        u = torch.arange(10, dtype=torch.double)-4.5
        g = torch.exp(-.5*(u/1.5)**2)
        kernel = torch.outer(g, g)/g.sum()**2
        ref = f.conv2d(f.pad(self.x, [3]*4, mode='reflect'), kernel.expand(3, 1, 10, 10),
                       stride=4, groups=3)
        torch.testing.assert_close(d.b, ref.flatten(2))
        self.assertEqual((c.rank, d.rank), (339, 2496))

    def test_joint_and_convergence(self):
        for problem in 'CD':
            o = Coupled(self.x, self.mask, problem, 1.5, 2)
            y = blocks(self.y)
            j = o.joint(y)
            torch.testing.assert_close(o.joint(j), j)
            torch.testing.assert_close(o.first(j), j)
            torch.testing.assert_close(o.second(j), j)
            torch.testing.assert_close(o.tangent(self.y-pixels(j)), torch.zeros_like(self.x))
            # Independent dense least squares on the first channel's unobserved entries.
            a = o.h.numpy()
            if problem == 'C':
                a = np.vstack([a, np.kron(np.eye(64), np.ones((1, 16))/16)])
            idx = ~o.mask[0].flatten().numpy()
            delta = (y-blocks(self.x))[0, 0].flatten().numpy()[idx]
            delta -= np.linalg.lstsq(a[:, idx], a[:, idx]@delta, rcond=None)[0]
            np.testing.assert_allclose((j-blocks(self.x))[0, 0].flatten().numpy()[idx], delta, atol=2e-12)
            z = o.sweep(y)
            self.assertGreater(float((z-j).norm()), .1)
            for _ in range(420):
                z = o.sweep(z)
            torch.testing.assert_close(z, j, atol=1e-10, rtol=0)

    def test_counts(self):
        cfg = dict(steps=64, budgets=[256, 512, 1024, 1920])
        curve = dict(sensitivity=np.linspace(0, 1, 64), error=np.ones(64))
        o = Coupled(self.x, self.mask, 'C', 1.5, 2)
        for (name, b), (r, plan) in schedules(cfg, curve, o.q).items():
            if plan is not None:
                self.assertEqual(sum(plan), b)
                continue
            policy = TimedPolicy(o, dict(cfg, reserve=r), name, b//64, plan, curve)
            cost = Cost()
            for i in range(64):
                policy.apply(blocks(self.y), i, cost)
            self.assertEqual(cost.sweeps, b)
            self.assertEqual(cost.residuals, 63)
            self.assertEqual(policy.counts[-1], r)

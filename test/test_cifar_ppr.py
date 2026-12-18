import unittest
import numpy as np

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from continuous_constraints.cifar_model import network
    from continuous_constraints.cifar_ppr import (
        Cost, Observations, Policy, blocks, methods, pixels, rms, rollout, step)


@unittest.skipIf(torch is None, 'requires torch')
class CifarTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(81)
        self.x = torch.randn(2, 3, 32, 32, dtype=torch.float64)
        m = torch.rand(2, 1, 64, 16).argsort(-1) < 12
        self.obs = Observations(torch.randn_like(self.x), m)

    def test_geometry_and_joint(self):
        obs = self.obs
        z = blocks(self.x)
        self.assertTrue(torch.equal(pixels(z), self.x))
        self.assertEqual(obs.rank, 2496)
        j = obs.joint(z)
        torch.testing.assert_close(j*obs.mask, obs.known)
        torch.testing.assert_close(j.mean(-1, keepdim=True), obs.avg)
        torch.testing.assert_close(obs.joint(j), j)
        a = torch.cat([torch.eye(16, dtype=z.dtype)[obs.mask[0, 0, 0]],
                       torch.ones(1, 16, dtype=z.dtype)/16])
        b = torch.cat([obs.known[0, 0, 0, obs.mask[0, 0, 0]], obs.avg[0, 0, 0]])
        y = z[0, 0, 0]
        torch.testing.assert_close(j[0, 0, 0], y+a.T@torch.linalg.solve(a@a.T, b-a@y))
        first = obs.sweep(z)
        torch.testing.assert_close(obs.error(first), rms(first-j))
        torch.testing.assert_close(obs.sweep(first)-j, .75*(first-j))
        torch.testing.assert_close(obs.tangent(pixels(first-j)), torch.zeros_like(self.x))
        with self.assertRaises(ValueError):
            Observations(self.x, torch.ones_like(obs.mask))

    def test_gradient_and_renoise(self):
        # Constant diagonal velocity Jacobian permits an independent PPR update.
        model = lambda x, t: 2*x
        cfg = dict(steps=2, gradient_scale=.25)
        noise = torch.ones_like(self.x)
        ctrl = Policy(self.obs, cfg, 'joint', 0, [0, 0])
        cost = Cost()
        actual = step(model, self.x, 0, noise, ctrl, cost)
        y = self.x+self.x.float().double()
        d = y+y.float().double()
        # d(y) = 2y. The VJP doubles the target residual.
        corrected = y-.25*(d-pixels(self.obs.joint(blocks(d))))
        expected = .5*(corrected+corrected.float().double())+.5*noise
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
        self.assertEqual((cost.model_calls, cost.vjps, cost.joint), (3, 1, 1))

    def test_all_budgets(self):
        cfg = dict(steps=64, known=12, sweeps=[1, 8, 30], budgets=[8, 30], reserve=112)
        curve = dict(transfer=np.ones(64), sensitivity=np.linspace(0, 1, 64), error=np.ones(64))
        for (name, k), plan in methods(cfg, curve).items():
            if plan is not None:
                self.assertEqual(len(plan), 64)
                self.assertEqual(sum(plan), 64*k)
                continue
            ctrl = Policy(self.obs, cfg, name, k, plan, curve)
            cost = Cost()
            for i in range(64):
                ctrl.apply(blocks(self.x), i, cost)
            if name != 'legacy-residual':
                self.assertEqual(ctrl.counts[-1], 112)
            self.assertEqual(cost.sweeps, k*64)
            self.assertEqual(cost.residuals, 64 if name == 'legacy-residual' else 63)

    def test_model_reload_and_clean_limit(self):
        model = network(8)
        clone = network(8)
        clone.load_state_dict(model.state_dict())
        clone.requires_grad_(False)
        cfg = dict(steps=2, gradient_scale=.25)
        ctrl = Policy(self.obs, cfg, 'uniform', 2, [2, 2])
        noises = torch.stack([self.x, self.x])
        prefix = []
        y, cost = rollout(clone, self.x, noises, ctrl, cache=prefix)
        z, _ = rollout(clone, prefix[1], noises, ctrl, start=1, delta=.01)
        torch.testing.assert_close(self.obs.tangent(z-y), torch.zeros_like(y))
        torch.testing.assert_close(rms(z-y), torch.full((2,), .01, dtype=y.dtype))
        self.assertEqual((cost.model_calls, cost.vjps, cost.sweeps), (4, 1, 4))

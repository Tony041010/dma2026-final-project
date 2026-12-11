import unittest
import tempfile
from pathlib import Path
import json
import numpy as np
from continuous_constraints.accounting import Cost
from continuous_constraints.constraints import angle_constraints
from continuous_constraints.sampling import split_project, reinterpolate, ode
from continuous_constraints.oracle import GaussianOracle
from continuous_constraints.angle_study import gaussian4, AngleConfig, run_angles
from continuous_constraints.angle_diagnostics import population
from continuous_constraints.angle_metrics import summarize_angle


class AngleTests(unittest.TestCase):
    def setUp(self):
        self.source = np.random.default_rng(7).normal(size=(19,4))
        self.target = np.array([2.,2.])
        self.data = gaussian4(.9)

    def test_fixed_intersection_conditional_and_rank(self):
        base = None
        for angle in [90.,45.,15.,5.]:
            canonical,c,families = angle_constraints(angle,self.target)
            tm,tc = self.data.conditional(c)
            np.testing.assert_allclose(tm,[2,2,1.8,1.8],atol=1e-12)
            np.testing.assert_allclose(tc[2:,2:],.19*np.eye(2),atol=1e-12)
            projected = c.project(self.source)
            np.testing.assert_allclose(projected[:,:2],np.tile(self.target,(19,1)),atol=1e-12)
            np.testing.assert_allclose(projected[:,2:],self.source[:,2:])
            self.assertEqual(np.linalg.matrix_rank(c.A),2)
            if base is not None:
                np.testing.assert_allclose(projected,base,atol=1e-12)
            base = projected
        for angle in [0.,-1.,np.nan,91.]:
            with self.assertRaises(ValueError):
                angle_constraints(angle,self.target)

    def test_split_limit_identity_and_accounting(self):
        canonical,c,families = angle_constraints(15.,self.target)
        errors = []
        for sweeps in [1,8,64,512]:
            cost = Cost()
            split = split_project(self.source,families,sweeps,7,cost)
            errors.append(canonical.distance(split).mean())
            np.testing.assert_array_equal(split[:,2:],self.source[:,2:])
            np.testing.assert_allclose(c.project(split),c.project(self.source),atol=1e-12)
            self.assertEqual(cost.sweeps,sweeps)
            self.assertEqual(cost.projection_calls,2*sweeps*3)
            self.assertEqual(cost.projection_examples,2*sweeps*19)
            self.assertEqual(cost.family_projection_examples,2*sweeps*19)
            self.assertEqual(cost.sweep_examples,sweeps*19)
            self.assertEqual(cost.projection_linear_solves,cost.projection_calls)
        self.assertTrue(all(b<a for a,b in zip(errors,errors[1:])))
        self.assertLess(errors[-1],1e-12)
        split = split_project(self.source,families,1,7,Cost())
        self.assertGreater(canonical.distance(split).mean(),.1)
        twice = split_project(split,families,1,7,Cost())
        self.assertGreater(np.linalg.norm(split-twice),.01)

    def test_feedback_population_and_independence(self):
        canonical,c,families = angle_constraints(5.,self.target)
        oracle = GaussianOracle(self.data)
        joint = reinterpolate(oracle,self.source,16,7,c)
        split = reinterpolate(oracle,self.source,16,7,c,families=families,sweeps=2)
        self.assertGreater(np.linalg.norm(split.samples[:,2:]-joint.samples[:,2:]),.1)
        self.assertEqual(split.cost.sweeps,32)
        # Probe full affine output map, independently compare matrix recurrence.
        probes = np.vstack([np.zeros(4),np.eye(4)])
        x = reinterpolate(oracle,probes,16,7,c,families=families,sweeps=2).samples
        m = x[0]
        a = (x[1:]-m).T
        predicted = population(self.data,canonical,c,families,16,(2,))['M5-S2']
        np.testing.assert_allclose(m,predicted['mean'],atol=1e-12)
        np.testing.assert_allclose(a@a.T,predicted['covariance'],atol=1e-12)
        independent = GaussianOracle(gaussian4(0.))
        a = reinterpolate(independent,self.source,16,7,c).samples
        b = reinterpolate(independent,self.source,16,7,c,families=families,sweeps=2).samples
        np.testing.assert_allclose(a[:,2:],b[:,2:],atol=1e-14)

    def test_metric_population_and_two_free_dimensions(self):
        canonical,c,_ = angle_constraints(5.,self.target)
        tm,tc = self.data.conditional(canonical)
        ref = self.data.conditional_draw(canonical,np.random.default_rng(2),40)
        x = ref.copy()
        x[:,3] += 3  # metric must see the second free coordinate
        x[0] = np.nan
        row = summarize_angle(x,ref,canonical,c,tm,tc,1e-10)
        self.assertEqual(row['attempts'],40)
        self.assertEqual(row['finite'],39)
        self.assertEqual(row['nonfinite'],1)
        self.assertAlmostEqual(row['canonical_feasible_fraction'],39/40)
        self.assertGreater(row['free_sliced_w1'],1.)
        x[:] = np.nan
        row = summarize_angle(x,ref,canonical,c,tm,tc,1e-10)
        self.assertIsNone(row['free_sliced_w1'])

    def test_four_dimensional_ode_refinement(self):
        oracle = GaussianOracle(self.data)
        exact = self.data.from_source(self.source)
        errors = [np.linalg.norm(ode(oracle,self.source,s,7).samples-exact) for s in [16,32,64,128]]
        self.assertTrue(all(b<a for a,b in zip(errors,errors[1:])))

    def test_tiny_runner_artifact_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            config = AngleConfig(samples=9,references=18,steps=3,batch=4,rhos=(.9,),angles=(90.,5.),sweeps=(1,2),refinement_steps=(),bootstrap=2)
            path = run_angles(config,Path(directory),Path(__file__).resolve().parents[1])
            self.assertEqual(json.loads((path/'status.json').read_text())['state'],'complete')
            summary = json.loads((path/'summary.json').read_text())
            self.assertEqual(len(summary),2)
            self.assertEqual(summary[0]['reference_hash'],summary[1]['reference_hash'])
            row = summary[1]['methods']['M5-S2']
            self.assertEqual(row['cost_total']['sweeps'],6)
            self.assertEqual(row['pre']['attempts'],9)
            self.assertEqual(row['post']['canonical_feasible_fraction'],1.)
            self.assertLess(summary[1]['terminal_split_identity_max_error'],1e-12)
            self.assertLess(summary[1]['feedback']['M5-S2']['oracle_linear_identity_max_error'],1e-12)

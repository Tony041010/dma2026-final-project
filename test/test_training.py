import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from continuous_constraints.constraints import Affine
from continuous_constraints.sampling import ode,reinterpolate,terminal
from continuous_constraints.flower import flower


@unittest.skipUnless(importlib.util.find_spec('torch'),'optional PyTorch dependency unavailable')
class TrainingTests(unittest.TestCase):
    def test_tiny_train_reload_inference_and_accounting(self):
        from continuous_constraints.training import TrainingConfig,train
        from continuous_constraints.model import load_checkpoint
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            config = TrainingConfig(width=8,depth=1,updates=3,batch=8,validation=16,validate_every=2)
            path = train(config,Path(tmp),root)
            model,metadata = load_checkpoint(path/'checkpoint.pt')
            second,_ = load_checkpoint(path/'checkpoint.pt')
            x = np.random.default_rng(2).normal(size=(8,2))
            np.testing.assert_array_equal(model.velocity(x,.4),second.velocity(x,.4))
            self.assertFalse(any(p.requires_grad for p in model.model.parameters()))
            c = Affine(np.array([[1.,0.]]),np.array([2.]))
            raw = ode(model,x,2,3,c)
            self.assertEqual(raw.cost.model_examples,16)
            self.assertEqual(raw.cost.oracle_calls,0)
            self.assertEqual(raw.cost.oracle_linear_solves,0)
            results = [terminal(raw.samples,c,3),reinterpolate(model,x,2,3,c),
                       flower(model,x,2,3,c,np.random.default_rng(3),np.random.default_rng(4))]
            for result in results:
                self.assertTrue(np.isfinite(result.samples).all())
                np.testing.assert_allclose(c.residual(result.samples),0,atol=1e-12)
            report=json.loads((path/'summary.json').read_text())
            self.assertEqual(report['checkpoint']['sha256'],metadata['sha256'])
            self.assertEqual(report['training_cost']['examples'],24)
            self.assertEqual(json.loads((path/'status.json').read_text())['state'],'complete')
            from continuous_constraints.pilot import Config,run
            evaluation = run(Config(samples=4,references=8,steps=2,batch=3,rhos=(.9,),
                                   targets=(2.,),refinement_steps=(),bootstrap=0),Path(tmp),root,
                             checkpoint=path/'checkpoint.pt')
            summary = json.loads((evaluation/'summary.json').read_text())[0]
            self.assertEqual(summary['checkpoint_sha256'],metadata['sha256'])
            self.assertEqual(summary['methods']['M0']['cost_total']['model_examples'],8)
            self.assertEqual(summary['methods']['M0']['cost_total']['oracle_linear_solves'],0)
            with self.assertRaises(ValueError):
                run(Config(rhos=(0.,)),Path(tmp),root,checkpoint=path/'checkpoint.pt')

    def test_four_dimensional_train_reload_and_split_inference(self):
        from continuous_constraints.training import TrainingConfig, train
        from continuous_constraints.model import load_checkpoint
        from continuous_constraints.angle_study import AngleConfig, run_angles
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            path = train(TrainingConfig(dimension=4,width=8,depth=1,updates=3,batch=8,
                                       validation=16,validate_every=2),Path(tmp),root)
            model,metadata = load_checkpoint(path/'checkpoint.pt')
            second,_ = load_checkpoint(path/'checkpoint.pt')
            x = np.random.default_rng(2).normal(size=(8,4))
            np.testing.assert_array_equal(model.velocity(x,.4),second.velocity(x,.4))
            config = AngleConfig(samples=4,references=8,steps=2,batch=3,rhos=(.9,),
                                 angles=(5.,),sweeps=(1,2),refinement_steps=())
            evaluation = run_angles(config,Path(tmp),root,path/'checkpoint.pt')
            row = json.loads((evaluation/'summary.json').read_text())[0]
            self.assertEqual(row['checkpoint_sha256'],metadata['sha256'])
            self.assertEqual(row['methods']['M5-S2']['cost_total']['model_examples'],8)
            self.assertEqual(row['methods']['M5-S2']['cost_total']['oracle_calls'],0)
            self.assertEqual(row['methods']['M5-S2']['cost_total']['sweeps'],4)
            self.assertEqual(row['methods']['M5-S2']['post']['canonical_feasible_fraction'],1.)

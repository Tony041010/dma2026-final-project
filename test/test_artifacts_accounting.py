import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from continuous_constraints.artifacts import array_hash,fresh_directory,write_json
from continuous_constraints.pilot import Config,load_config

ROOT = Path(__file__).resolve().parents[1]


class ArtifactTests(unittest.TestCase):
    def test_fresh_runs_and_strict_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = fresh_directory(Path(tmp),'test')
            b = fresh_directory(Path(tmp),'test')
            self.assertNotEqual(a,b)
            write_json(a/'x.json',{'value':np.nan,'x':np.array([1.,np.inf])})
            self.assertEqual(json.loads((a/'x.json').read_text()),{'value':None,'x':[1.,None]})
        self.assertNotEqual(array_hash(np.ones(2)),array_hash(np.ones(2,dtype='float32')))

    def test_config_validation(self):
        load_config(ROOT/'configs/pilot_gaussian2d.toml')
        for kwargs in [{'steps':0},{'rhos':(1.,)},{'seed':-1},{'device':'cuda'},
                       {'threads':0},{'rhos':(.9,.9)},{'refinement_steps':(0,)}, {'bootstrap':-1}]:
            with self.assertRaises(ValueError):
                Config(**kwargs).validate()

    def test_cli_smoke_artifact_contract_and_m1_pairing(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ,PYTHONPATH=str(ROOT/'src'))
            result = subprocess.run([sys.executable,'-m','continuous_constraints','smoke',
                                     '--config',str(ROOT/'configs/pilot_gaussian2d.toml'),
                                     '--output',tmp],cwd=ROOT,env=env,text=True,capture_output=True,timeout=90)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            runs = list(Path(tmp).iterdir())
            self.assertEqual(len(runs),1)
            run = runs[0]
            self.assertEqual(json.loads((run/'status.json').read_text())['state'],'complete')
            cfg = json.loads((run/'config.json').read_text())
            self.assertEqual(cfg['run_kind'],'smoke')
            self.assertEqual(cfg['samples'],12)
            summaries = json.loads((run/'summary.json').read_text())
            self.assertEqual(len(summaries),2)
            for summary in summaries:
                case = run/summary['case']
                with np.load(case/'M0.npz') as m0, np.load(case/'M1.npz') as m1:
                    np.testing.assert_array_equal(m0['pre'][:,1],m1['pre'][:,1])
                self.assertEqual(summary['methods']['M1']['shared_upstream'],'M0')
                self.assertTrue((case/'density.png').is_file())
                self.assertEqual(summary['methods']['F0']['cost_incremental']['normal_draws'],192)
                self.assertIn('M3-unsteered',summary['methods'])
            provenance = json.loads((run/'provenance.json').read_text())
            self.assertTrue(provenance['source_hashes'])
            self.assertEqual(provenance['thread_environment']['OPENBLAS_NUM_THREADS'],'1')

    def test_run_command_refinement_uses_paired_inputs(self):
        # Tiny CLI execution check, not a scientific experiment.
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp)/'tiny.toml'
            config.write_text('samples=4\nreferences=8\nsteps=3\nbatch=3\nrhos=[0.9]\ntargets=[2.0]\nrefinement_steps=[2,4]\nbootstrap=0\n')
            output = Path(tmp)/'runs'
            env = dict(os.environ,PYTHONPATH=str(ROOT/'src'))
            result = subprocess.run([sys.executable,'-m','continuous_constraints','run',
                                     '--config',str(config),'--output',str(output)],
                                    cwd=ROOT,env=env,text=True,capture_output=True,timeout=90)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            run = next(output.iterdir())
            summaries = json.loads((run/'summary.json').read_text())
            self.assertEqual(len(summaries),3)
            self.assertEqual(len({s['hashes']['source'] for s in summaries}),1)
            self.assertEqual(len({s['hashes']['reference'] for s in summaries}),1)
            self.assertTrue((run/'refinement.png').is_file())
            for s in summaries:
                total = s['methods']['M1']['cost_total']
                self.assertEqual(total['oracle_examples'],4*s['steps'])
                self.assertEqual(total['projection_examples'],4)

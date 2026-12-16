"""Integration checks using explicit test fixtures, not research measurements."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


class CommandLineTests(unittest.TestCase):
    def test_evaluation_from_another_working_directory(self):
        with tempfile.TemporaryDirectory() as td:
            temp = Path(td)
            for kind, scores, labels in [
                ('test', np.r_[np.full(4, .1), np.full(3, 1.)], [0]*4 + [1]*3),
                ('cal', np.linspace(.4, .85, 20), [0]*20),
            ]:
                directory = temp/kind/'fixture'/'FixtureDataset'
                directory.mkdir(parents=True)
                maps = np.broadcast_to(scores[:, None, None], (len(scores), 256, 256)).astype('float32').copy()
                np.savez_compressed(directory/'unit.npz', preds=maps,
                    preds_image=scores, labels=labels, masks=np.zeros_like(maps))
            config = temp/'paths.yaml'
            config.write_text(yaml.safe_dump(dict(project_root=str(ROOT),
                dump_root=str(temp/'test'), results_dir=str(temp/'new-results'),
                source_domain='VisA', epoch=None)))
            env = dict(os.environ, CALZSAD_CONFIG=str(config))
            result = subprocess.run([sys.executable, str(ROOT/'scripts/21_operational.py'),
                '--model', 'fixture', '--cal_root', str(temp/'cal'),
                '--Ks', '20', '--alphas', '0.05', '--seeds', '8', '--scores', 'top1pct'],
                cwd=temp, env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            table = pd.read_csv(temp/'new-results/operational_main_fixture_caltrain.csv')
            self.assertEqual(len(table), 1)
            self.assertEqual(float(table.macro_fpr.iloc[0]), 0.)
            self.assertEqual(float(table.macro_f1.iloc[0]), 1.)

    def test_verifier_rejects_missing_reference_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            result = subprocess.run([sys.executable, str(ROOT/'scripts/30_verify_paper_numbers.py'),
                '--results-dir', td], cwd=td, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Missing reference files', result.stderr)

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from calzsad.config import load_config, ROOT


class ConfigTests(unittest.TestCase):
    def test_read_only_config_and_relative_paths(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / 'not-created'
            config = Path(td) / 'paths.yaml'
            config.write_text(f'project_root: {root}\ndump_root: dumps\nresults_dir: outputs/results\n')
            cfg = load_config(config)
            self.assertEqual(cfg['dump_root'], str(root / 'dumps'))
            self.assertFalse(root.exists())

    def test_environment_override(self):
        with tempfile.TemporaryDirectory() as td:
            config = Path(td) / 'paths.yaml'
            config.write_text('project_root: .\nsource_domain: VisA\n')
            with patch.dict(os.environ, {'CALZSAD_CONFIG': str(config)}):
                cfg = load_config()
            self.assertEqual(cfg['project_root'], str(ROOT))
            self.assertEqual(cfg['source_domain'], 'VisA')

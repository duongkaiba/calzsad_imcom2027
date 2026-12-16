"""Portable path configuration; loading configuration never creates directories."""
import os
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
PATH_KEYS = ('data_root', 'dump_root', 'results_dir', 'figs_dir', 'aaclip_repo',
             'aaclip_checkpoint', 'anomalyclip_repo', 'anomalyclip_checkpoint',
             'adaclip_repo', 'winclip_repo')


def load_config(path=None):
    """Read explicit config, CALZSAD_CONFIG, local override, or shipped defaults.

    Relative project_root is resolved from the release root. Other path keys
    are resolved from project_root. Input data and detector directories are
    never created implicitly. Scientific settings are passed through unchanged.
    """
    local = ROOT / 'configs/paths.local.yaml'
    selected = path or os.environ.get('CALZSAD_CONFIG') or (local if local.exists() else ROOT / 'configs/paths.yaml')
    with open(Path(selected).expanduser(), encoding='utf-8') as stream:
        cfg = yaml.safe_load(stream)
    if not isinstance(cfg, dict):
        raise ValueError('Path configuration must be a YAML mapping')
    def resolve(value, base):
        p = Path(os.path.expandvars(str(value))).expanduser()
        return str((base / p).resolve() if not p.is_absolute() else p.resolve())
    cfg['project_root'] = resolve(cfg.get('project_root', '.'), ROOT)
    for key in PATH_KEYS:
        if key in cfg and cfg[key] is not None:
            cfg[key] = resolve(cfg[key], Path(cfg['project_root']))
    return cfg


def resolve_dataset_path(cfg, dataset_key):
    return os.path.join(cfg['data_root'], cfg['dataset_paths'].get(dataset_key, dataset_key))

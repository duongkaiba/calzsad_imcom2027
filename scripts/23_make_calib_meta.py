#!/usr/bin/env python3
"""
23_make_calib_meta.py — Build the CAL-ZSAD calibration pool from TRAIN-NORMAL images.

Why this exists
---------------
Until now calibration normals were carved out of the *test* split. That has two
costs the paper cannot defend: (i) the `n_test_normals >= K+5` filter silently
dropped 6/15 MVTec and 1/3 BTAD classes at K=20, and (ii) it shrinks the very
test pool the operating point is measured on. Every dataset here ships a
train split that is all-normal (200-400 images per class for the industrial
sets), which is exactly what a deployment can collect. That is the calibration
pool, matching the protocol locked for MVTec AD 2 (`validation` = calibration
pool only).

Output: an AA-CLIP-style jsonl per dataset, so all four dump scripts can consume
it unchanged (they already read `dataset/metadata/<ds>/<meta>.jsonl`):

    {"image_path": "bottle/train/good/000.png", "label": 0, "class_name": "bottle"}

The jsonl IS the reproducibility record: it pins exactly which images form the
pool, so the sampled subset never has to be re-derived.

Pool size is capped per class (default 160) to bound inference cost while still
supporting the K=80 sweep. Classes with fewer train normals are kept in full and
reported; K values above their pool size must be recorded as unavailable, not
sampled with replacement.

Usage:
    python scripts/23_make_calib_meta.py
    python scripts/23_make_calib_meta.py --cap 160 --datasets MVTec BTAD
"""
import os
import sys
import json
import glob
import argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from calzsad.config import load_config, resolve_dataset_path

AACLIP_META = os.path.join(load_config()['aaclip_repo'], 'dataset', 'metadata')

EXTS = ('*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tif', '*.tiff')

# How train-normal images are laid out, per dataset.
#   'per_class': <root>/<class>/train/<normal_dir>/*
#   'single'   : <root>/train/<normal_dir>/*, one class named after the dataset
LAYOUT = {
    'MVTec':  dict(mode='per_class', normal_dir='good'),
    'MPDD':   dict(mode='per_class', normal_dir='good'),
    'BTAD':   dict(mode='per_class', normal_dir='ok'),
    'Brain':  dict(mode='single', normal_dir='good'),
    'Liver':  dict(mode='single', normal_dir='good'),
    'Retina': dict(mode='single', normal_dir='good'),
}
DEFAULT_DATASETS = list(LAYOUT)
DEFAULT_CAP = 160
SEED = 0


def _list_images(d):
    out = []
    for e in EXTS:
        out.extend(glob.glob(os.path.join(d, e)))
    return sorted(out)


def collect(base, ds):
    """Return {class_name: [abs image paths]} for the train-normal split."""
    spec = LAYOUT[ds]
    nd = spec['normal_dir']
    if spec['mode'] == 'single':
        return {ds: _list_images(os.path.join(base, 'train', nd))}
    out = {}
    for d in sorted(glob.glob(os.path.join(base, '*'))):
        if not os.path.isdir(d):
            continue
        imgs = _list_images(os.path.join(d, 'train', nd))
        if imgs:
            out[os.path.basename(d)] = imgs
    return out


def subsample(paths, cap, seed=SEED):
    """Deterministic even-spaced subsample; keeps acquisition order coverage."""
    if cap <= 0 or len(paths) <= cap:
        return paths
    idx = np.linspace(0, len(paths) - 1, cap).round().astype(int)
    return [paths[i] for i in sorted(set(idx.tolist()))]


def write_anomalyclip_meta(base, by_cls, cap, out_name):
    """Mirror the same pool as an AnomalyCLIP/AdaCLIP-style meta json.

    Those detectors read `<data_root>/meta.json[<mode>]` rather than the AA-CLIP
    jsonl. Writing the identical image list here is what makes the calibration
    pool byte-for-byte the same across all four detectors, so cross-detector
    comparisons are not confounded by different calibration images.
    Stored under the 'test' key so the loader needs no mode change.
    """
    # AnomalyCLIP/AdaCLIP name the medical classes in lower case ('brain'),
    # while AA-CLIP/WinCLIP use 'Brain'. AdaCLIP looks the class up by an
    # explicit name, so the mirror must use the lower-case form; the AA-CLIP
    # jsonl keeps its own casing and the analysis joins case-insensitively.
    entries = {}
    for cname, paths in by_cls.items():
        key = cname.lower()
        sel = subsample(paths, cap)
        entries[key] = [dict(img_path=os.path.relpath(p, base), mask_path='',
                             cls_name=key, specie_name='good', anomaly=0)
                        for p in sel]
    out = os.path.join(base, out_name)
    with open(out, 'w') as f:
        json.dump({'test': entries, 'train': entries}, f)
    return out


def main():
    ap = argparse.ArgumentParser(description='Build train-normal calibration meta')
    ap.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    ap.add_argument('--cap', type=int, default=DEFAULT_CAP,
                    help='max calibration images per class (0 = all)')
    ap.add_argument('--name', default='calib-normal',
                    help='jsonl basename written under metadata/<ds>/')
    args = ap.parse_args()

    cfg = load_config()
    # The mirror name is tied to --name so that a full-pool run cannot overwrite
    # the capped mirror (or vice versa); the two must coexist to be comparable.
    mirror_name = ('meta_calib.json' if args.name == 'calib-normal'
                   else 'meta_%s.json' % args.name.replace('-', '_'))
    summary = []
    for ds in args.datasets:
        if ds not in LAYOUT:
            print('  !! no layout rule for', ds)
            continue
        base = resolve_dataset_path(cfg, ds)
        if not os.path.isdir(base):
            print('  !! data dir missing for %s: %s' % (ds, base))
            continue
        by_cls = collect(base, ds)
        if not by_cls:
            print('  !! no train-normal images found for', ds)
            continue

        out_dir = os.path.join(AACLIP_META, ds)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, args.name + '.jsonl')
        n_tot = 0
        with open(out_path, 'w') as f:
            for cname, paths in by_cls.items():
                sel = subsample(paths, args.cap)
                for p in sel:
                    rel = os.path.relpath(p, base)
                    f.write(json.dumps(dict(image_path=rel, label=0,
                                            class_name=cname)) + '\n')
                n_tot += len(sel)
                summary.append(dict(dataset=ds, class_name=cname,
                                    n_available=len(paths), n_pool=len(sel),
                                    max_K=len(sel)))
        mj = write_anomalyclip_meta(base, by_cls, args.cap, mirror_name)
        print('%-8s classes=%2d pool=%5d -> %s'
              % (ds, len(by_cls), n_tot, os.path.relpath(out_path, os.getcwd())))
        print('%-8s %s' % ('', 'mirror -> ' + mj))

    print('\n--- classes whose pool is below the largest planned K (80) ---')
    short = [s for s in summary if s['max_K'] < 80]
    if short:
        for s in short:
            print('  %-8s %-14s available=%4d pool=%4d  (K=80 unavailable)'
                  % (s['dataset'], s['class_name'], s['n_available'], s['n_pool']))
    else:
        print('  none')

    import pandas as pd
    os.makedirs(cfg['results_dir'], exist_ok=True)
    suffix = '' if args.name == 'calib-normal' else '_' + args.name.replace('-', '_')
    p = os.path.join(cfg['results_dir'],
                     'calibration_pool_audit%s.csv' % suffix)
    pd.DataFrame(summary).to_csv(p, index=False)
    print('\naudit ->', p)


if __name__ == '__main__':
    main()

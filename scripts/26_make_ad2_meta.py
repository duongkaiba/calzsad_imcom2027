#!/usr/bin/env python3
"""
26_make_ad2_meta.py — Register MVTec AD 2 for all four detectors.

Verified layout (one directory per class):

    <class>/train/good/                     all-normal, regular lighting
    <class>/validation/good/                all-normal, REGULAR LIGHTING ONLY
    <class>/test_public/good/               normal, 6 lighting conditions
    <class>/test_public/bad/                anomalous, 6 lighting conditions
    <class>/test_public/ground_truth/bad/   masks, <stem>_mask.png
    <class>/test_private/                   flat, private labels
    <class>/test_private_mixed/             flat, private labels

The lighting condition is encoded in the FILENAME (`000_regular.png`,
`000_overexposed.png`, `000_shift_1.png`, ...). That is what makes this dataset
the confirmation experiment for the exchangeability boundary: the calibration
pool (`validation`) contains regular lighting only, while `test_public` contains
five further conditions the calibration set never saw. So a labelled
distribution-shift analysis is possible WITHOUT the private evaluation server.

Split roles, locked (docs/GENCLIP_MVTECAD2_EXPERIMENT_PLAN.md):
    train               -> NOT USED (no training, and not mixed into calibration)
    validation          -> the ONLY calibration pool
    test_public         -> labelled evaluation, split by lighting condition
    test_private*       -> server only, out of scope here

Outputs
-------
AA-CLIP-style jsonl under AA-CLIP/dataset/metadata/MVTecAD2/ (for WinCLIP and
AA-CLIP via --meta), plus AnomalyCLIP/AdaCLIP-style json at the dataset root
(via the ANOMALYCLIP_META / ADACLIP_META hooks). Both are written from one
discovery pass so the calibration pool is identical across detectors.

The test jsonl is ordered by (condition, label, filename) and the resulting
per-class condition/label vectors are saved to
`results/ad2_condition_index.json`. Dumps store no paths, so that index is how
predictions are later split by lighting condition; the consumer asserts that the
dump length matches before using it, and refuses to guess if it does not.

Nothing here modifies or moves the downloaded data.

Usage:
    python scripts/26_make_ad2_meta.py --probe     # inspect layout only
    python scripts/26_make_ad2_meta.py
"""
import os
import re
import sys
import json
import glob
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from calzsad.config import load_config, resolve_dataset_path

AACLIP_META = os.path.join(load_config()['aaclip_repo'], 'dataset', 'metadata')


def _images(d):
    if not os.path.isdir(d):
        return []
    return sorted(f for f in glob.glob(os.path.join(d, '*'))
                  if f.lower().endswith(EXTS))


def condition_of(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    m = COND_RE.match(stem)
    return m.group(1) if m else 'unknown'


def find_mask(base, cls, img_path):
    stem = os.path.splitext(os.path.basename(img_path))[0]
    root = os.path.join(base, cls, TEST_SPLIT, GT_DIR, ANOMALY_DIR)
    for pat in (stem + '_mask', stem):
        for e in EXTS:
            p = os.path.join(root, pat + e)
            if os.path.exists(p):
                return os.path.relpath(p, base)
    return ''


def discover(base):
    out = {}
    for cdir in sorted(glob.glob(os.path.join(base, '*'))):
        if not os.path.isdir(cdir):
            continue
        cls = os.path.basename(cdir)
        cal = _images(os.path.join(cdir, CAL_SPLIT, NORMAL_DIR))
        te_n = _images(os.path.join(cdir, TEST_SPLIT, NORMAL_DIR))
        te_a = _images(os.path.join(cdir, TEST_SPLIT, ANOMALY_DIR))
        if not (cal or te_n or te_a):
            continue
        out[cls] = dict(cal=cal, test_normal=te_n, test_anomaly=te_a,
                        train=_images(os.path.join(cdir, 'train', NORMAL_DIR)))
    return out


def _cap(paths, cap):
    if cap <= 0 or len(paths) <= cap:
        return paths
    import numpy as np
    idx = np.linspace(0, len(paths) - 1, cap).round().astype(int)
    return [paths[i] for i in sorted(set(idx.tolist()))]


def main():
    ap = argparse.ArgumentParser(description='Register MVTec AD 2')
    ap.add_argument('--cap', type=int, default=DEFAULT_CAP)
    ap.add_argument('--probe', action='store_true')
    args = ap.parse_args()

    cfg = load_config()
    base = resolve_dataset_path(cfg, DS_KEY)
    if not os.path.isdir(base):
        cands = [d for d in glob.glob(os.path.join(cfg['data_root'], '*'))
                 if os.path.isdir(d) and 'mvtec_ad_2' in os.path.basename(d).lower()]
        if not cands:
            print('MVTec AD 2 not found under', cfg['data_root'])
            sys.exit(1)
        base = cands[0]
    print('base:', base)

    tree = discover(base)
    if not tree:
        print('no classes discovered — check the extracted layout')
        sys.exit(1)

    # ---------------- layout audit ----------------
    print('\n%-12s %6s %6s %6s %6s %6s  %s'
          % ('class', 'train', 'valid', 'te_ok', 'te_bad', 'masks', 'cal conditions'))
    all_conds = set()
    for cls, d in tree.items():
        nm = sum(1 for p in d['test_anomaly'] if find_mask(base, cls, p))
        cal_conds = sorted({condition_of(p) for p in d['cal']})
        te_conds = {condition_of(p) for p in d['test_normal']}
        all_conds |= te_conds
        print('%-12s %6d %6d %6d %6d %6d  %s'
              % (cls, len(d['train']), len(d['cal']), len(d['test_normal']),
                 len(d['test_anomaly']), nm, ','.join(cal_conds)))
    print('\nclasses: %d' % len(tree))
    print('test_public lighting conditions: %s' % ', '.join(sorted(all_conds)))
    print('smallest validation pool: %d  -> largest usable K'
          % min(len(d['cal']) for d in tree.values()))
    if args.probe:
        return

    # ---------------- calibration pool: validation normals ----------------
    cal_records, cal_entries, audit = [], {}, []
    for cls, d in tree.items():
        sel = _cap(d['cal'], args.cap)
        if not sel:
            print('  !! no validation normals for', cls)
            continue
        for p in sel:
            cal_records.append(dict(image_path=os.path.relpath(p, base),
                                    label=0, class_name=cls))
        cal_entries[cls] = [dict(img_path=os.path.relpath(p, base), mask_path='',
                                 cls_name=cls, specie_name='good', anomaly=0)
                            for p in sel]
        audit.append(dict(dataset=DS_KEY, class_name=cls, split=CAL_SPLIT,
                          n_available=len(d['cal']), n_pool=len(sel),
                          max_K=len(sel),
                          conditions=','.join(sorted({condition_of(p)
                                                      for p in sel}))))

    # ---- labelled evaluation: test_public, ordered by (condition, label, name)
    test_records, test_entries, cond_index = [], {}, {}
    for cls, d in tree.items():
        items = ([(condition_of(p), 0, p, '') for p in d['test_normal']]
                 + [(condition_of(p), 1, p, find_mask(base, cls, p))
                    for p in d['test_anomaly']])
        items.sort(key=lambda t: (t[0], t[1], os.path.basename(t[2])))
        recs, ents, conds, labels = [], [], [], []
        for cond, lab, p, mask in items:
            rel = os.path.relpath(p, base)
            r = dict(image_path=rel, label=lab, class_name=cls)
            if lab and mask:
                r['mask_path'] = mask
            recs.append(r)
            ents.append(dict(img_path=rel, mask_path=mask, cls_name=cls,
                             specie_name=(ANOMALY_DIR if lab else NORMAL_DIR),
                             anomaly=lab))
            conds.append(cond)
            labels.append(lab)
        test_records.extend(recs)
        test_entries[cls] = ents
        cond_index[cls] = dict(n=len(items), conditions=conds, labels=labels)

    md = os.path.join(AACLIP_META, DS_KEY)
    os.makedirs(md, exist_ok=True)

    def wj(path, records):
        with open(path, 'w') as f:
            for r in records:
                f.write(json.dumps(r) + '\n')
        return path

    def wm(path, entries):
        with open(path, 'w') as f:
            json.dump({'test': entries, 'train': entries}, f)
        return path

    print('\nwrote:')
    print(' ', wj(os.path.join(md, 'ad2-calib.jsonl'), cal_records),
          '(%d images)' % len(cal_records))
    print(' ', wj(os.path.join(md, 'ad2-testpub.jsonl'), test_records),
          '(%d images)' % len(test_records))
    print(' ', wm(os.path.join(base, 'meta_ad2_calib.json'), cal_entries))
    print(' ', wm(os.path.join(base, 'meta_ad2_testpub.json'), test_entries))
    if not os.path.exists(os.path.join(base, 'meta.json')):
        print(' ', wm(os.path.join(base, 'meta.json'), test_entries))

    rd = cfg['results_dir']
    os.makedirs(rd, exist_ok=True)
    ip = os.path.join(rd, 'ad2_condition_index.json')
    with open(ip, 'w') as f:
        json.dump(cond_index, f)
    print(' ', ip)

    import pandas as pd
    p = os.path.join(rd, 'ad2_pool_audit.csv')
    pd.DataFrame(audit).to_csv(p, index=False)
    print(' ', p)

    print('\nclass list for detector registries:\n  %r' % sorted(tree))
    kmax = min(a['n_pool'] for a in audit)
    print('\nK sweep is limited to K <= %d by the smallest validation pool.'
          % kmax)


if __name__ == '__main__':
    main()

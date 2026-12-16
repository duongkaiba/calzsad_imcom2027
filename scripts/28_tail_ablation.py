#!/usr/bin/env python3
"""
28_tail_ablation.py — Which readout of the anomaly map should the operating
point be built on?

Compares, at the SAME false-positive budget and with the same train-normal
calibration protocol:

    orig      the detector's own image-level score
    mean      mean of the whole anomaly map
    max       maximum of the map
    q99       the 99th percentile of the map (a threshold VALUE)
    top1pct   mean of the pixels at or above that percentile   <- locked choice

`q99` and `top1pct` are different statistics and must not be conflated.

The locked choice is `top1pct` for every detector. This ablation is what makes
that lock honest: it reports the cases where another statistic wins, rather than
selecting the best statistic per detector, which would be tuning on the target.

Metrics are macro averages over classes (the class is the unit, because the
threshold is per class). `ceiling` is max recall s.t. FPR_c <= alpha and is the
column that isolates separability from threshold placement.

Usage:
    python scripts/28_tail_ablation.py
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from calzsad.config import load_config
from calzsad.data import list_datasets, unique_datasets, load_classes
from calzsad.metrics import has_both
from calzsad.method import (conformal_threshold, tail_image_score)
from calzsad.evaluation import (operating_point, recall_ceiling, COMPLIANCE_EPS, draw_calibration)

KINDS = ['orig', 'mean', 'max', 'q99', 'top1pct']


def readout(c, kind):
    if kind == 'orig':
        return c['img_score'].astype(np.float32)
    f = c['maps'].reshape(len(c['maps']), -1).astype(np.float32)
    if kind == 'mean':
        return f.mean(1)
    if kind == 'max':
        return f.max(1)
    if kind == 'q99':
        return np.quantile(f, 0.99, axis=1)
    if kind == 'top1pct':
        return tail_image_score(c['maps'])
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser(description='Anomaly-map readout ablation')
    ap.add_argument('--models', nargs='+',
                    default=['winclip', 'anomalyclip', 'adaclip', 'aaclip'])
    ap.add_argument('--cal_root', default='dumps_cal')
    ap.add_argument('--K', type=int, default=20)
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--seeds', type=int, default=8)
    ap.add_argument('--exclude', nargs='*', default=['MVTecAD2', 'VisA'],
                    help='datasets to leave out; MVTec AD 2 is reported '
                         'separately and VisA is a source domain')
    args = ap.parse_args()

    cfg = load_config()
    rows = []
    for m in args.models:
        dump_dir = os.path.join(cfg['dump_root'], m)
        cal_dir = os.path.join(args.cal_root, m)
        if not os.path.isdir(cal_dir):
            print('  skip (no calibration dumps):', m)
            continue
        for ds in unique_datasets(list_datasets(dump_dir)):
            if ds in set(args.exclude):
                continue
            if not os.path.isdir(os.path.join(cal_dir, ds)):
                continue
            pool = {p['class_name'].lower(): p
                    for p in load_classes(cal_dir, ds)}
            for c in load_classes(dump_dir, ds, epoch=cfg.get('epoch')):
                p = pool.get(c['class_name'].lower())
                if p is None or not has_both(c['img_label']):
                    continue
                y = c['img_label']
                for kind in KINDS:
                    s_te, s_cal = readout(c, kind), readout(p, kind)
                    if len(s_cal) < args.K:
                        continue
                    per = []
                    for seed in range(args.seeds):
                        ref = draw_calibration(seed, c['class_name'],
                                               len(s_cal), args.K)
                        t, feas = conformal_threshold(s_cal[ref], args.alpha)
                        per.append(operating_point(s_te, y, t))
                    rows.append(dict(
                        detector=m, dataset=ds, class_name=c['class_name'],
                        readout=kind,
                        f1=float(np.mean([r['f1'] for r in per])),
                        fpr=float(np.mean([r['fpr'] for r in per])),
                        recall=float(np.mean([r['recall'] for r in per])),
                        ceiling=recall_ceiling(s_te, y, args.alpha)))
            print('  done %s / %s' % (m, ds))

    df = pd.DataFrame(rows)
    rd = cfg['results_dir']
    os.makedirs(rd, exist_ok=True)
    df.to_csv(os.path.join(rd, 'tail_ablation_perclass.csv'), index=False)

    df['compliant'] = df.fpr <= args.alpha + COMPLIANCE_EPS + 1e-12
    g = (df.groupby(['detector', 'readout'])
           .agg(classes=('class_name', 'nunique'), f1=('f1', 'mean'),
                fpr=('fpr', 'mean'), recall=('recall', 'mean'),
                ceiling=('ceiling', 'mean'), compliance=('compliant', 'mean'))
           .reset_index())
    for c in ['f1', 'fpr', 'recall', 'ceiling', 'compliance']:
        g[c] = (100 * g[c]).round(1)
    g['readout'] = pd.Categorical(g.readout, KINDS, ordered=True)
    g = g.sort_values(['detector', 'readout'])
    g.to_csv(os.path.join(rd, 'tail_ablation.csv'), index=False)

    print('\n== readout ablation (K=%d, alpha=%d%%, macro over classes) =='
          % (args.K, 100 * args.alpha))
    for m, sub in g.groupby('detector'):
        print('\n%s (%d classes)' % (m, sub.classes.iloc[0]))
        print(sub[['readout', 'f1', 'fpr', 'recall', 'ceiling',
                   'compliance']].to_string(index=False))

    print('\n-- best readout per detector, by ceiling (separability at budget) --')
    for m, sub in g.groupby('detector'):
        b = sub.loc[sub.ceiling.idxmax()]
        print('  %-12s %-8s ceiling=%.1f   (locked top1pct=%.1f)'
              % (m, b.readout, b.ceiling,
                 sub[sub.readout == 'top1pct'].ceiling.iloc[0]))
    print('\nwrote tail_ablation.csv, tail_ablation_perclass.csv')


if __name__ == '__main__':
    main()

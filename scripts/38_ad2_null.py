#!/usr/bin/env python3
"""
38_ad2_null.py — The same finite-sample null, applied to MVTec AD 2.

Section VI-D reads MVTec AD 2 as the class-wise deviation reproducing "at
larger magnitude". Its per-cell sample sizes are SMALLER than the main
benchmark's, not larger: 4 to 12 normal evaluation images per (class,
condition) against a median of 30 on the six primary datasets, and the
calibration pool is 19 to 48 images. So the null band has to be computed here
before the larger magnitude can be read as a larger effect.

Null: perfect exchangeability. One iid distribution per class supplies the
validation pool and the normal evaluation images of every condition (i.e. no
lighting effect at all), with the real pool size, the real per-condition
n_normal, K=19 and 8 seeds. Aggregation follows the manuscript: per (condition,
seed) macro over the 8 classes, worst = maximum over classes, compliance =
fraction within alpha+eps; average over seeds, then average over the six
retained conditions.

Usage:
    python scripts/38_ad2_null.py --reps 2000
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lib.operational import conformal_threshold  # noqa: E402

FROZEN = os.path.join(os.path.dirname(__file__), '..', 'results', 'paper',
                      'frozen_image_level')
OUT = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'results',
                   'reviewer_response')
DETECTORS = ['winclip', 'anomalyclip', 'adaclip', 'aaclip']
K, ALPHA, EPS, SEEDS = 19, 0.05, 0.02, 8
DROP = 'shift_4'


def geometry():
    p = pd.read_csv(os.path.join(FROZEN, 'ad2_shift_perclass.csv'))
    p = p[(p.condition != DROP) & (p.K == K)]
    g = p.groupby(['class_name', 'condition']).agg(
        pool=('pool', 'first'), n=('n_normal', 'first')).reset_index()
    return g, sorted(p.condition.unique()), sorted(p.class_name.unique())


def observed():
    """The manuscript's AD 2 aggregation, as the verifier computes it.

    Every (class, condition) cell of the six retained conditions enters one
    pool, averaged within a seed and then over the 8 seeds. This is the
    aggregation behind the macro FPR and compliance figures quoted in
    Section VI-D, so the null below uses it too. `worst_FPR` is kept as a
    secondary column, taken as the maximum over classes within a condition and
    then averaged, and is not quoted in the manuscript.
    """
    a = pd.read_csv(os.path.join(FROZEN, 'ad2_shift_perclass.csv'))
    a = a[(a.status == 'ok') & (a.K == K) & (a.condition != DROP)].copy()
    a['compliant'] = a.fpr <= ALPHA + EPS + 1e-12
    rows = {}
    for det, g in a.groupby('detector'):
        ps = g.groupby('seed').agg(fpr=('fpr', 'mean'),
                                   compliance=('compliant', 'mean')).mean()
        w = g.groupby(['condition', 'seed']).fpr.max().groupby('seed').mean()
        rows[det] = dict(macro_FPR=100 * ps.fpr, worst_FPR=100 * w.mean(),
                         compliance=100 * ps.compliance)
    return pd.DataFrame(rows).T


def aggregate(fpr, conds, classes):
    """fpr[(cond, cls)] -> (SEEDS,) arrays; manuscript aggregation.

    Not every class appears under every condition (`fruit_jelly` is absent from
    two), so each condition aggregates over the classes it actually has, which
    is what the frozen per-condition rows do.
    """
    cells = np.stack([v for v in fpr.values()], 1)         # (SEEDS, n_cell)
    worst = [np.stack([fpr[(cd, c)] for c in classes if (cd, c) in fpr],
                      1).max(1).mean() for cd in conds]
    return (100 * cells.mean(1).mean(), 100 * float(np.mean(worst)),
            100 * (cells <= ALPHA + EPS + 1e-12).mean(1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    g, conds, classes = geometry()
    geo = {(r.class_name, r.condition): (int(r.pool), int(r.n))
           for r in g.itertuples()}
    print('AD 2 null geometry: %d classes x %d conditions, pool %d..%d, '
          'n_normal %d..%d' % (len(classes), len(conds), g.pool.min(),
                               g.pool.max(), g.n.min(), g.n.max()))
    rng = np.random.default_rng(args.seed)
    stats_ = np.empty((args.reps, 3))
    for r in range(args.reps):
        fpr = {}
        for c in classes:
            npool = next(geo[(c, cd)][0] for cd in conds if (c, cd) in geo)
            pool = np.sort(rng.random(npool))
            ths = np.array([conformal_threshold(
                pool[rng.choice(npool, K, replace=False)], ALPHA)[0]
                for _ in range(SEEDS)])
            for cd in conds:
                if (c, cd) not in geo:
                    continue
                n = geo[(c, cd)][1]
                test = rng.random(n)
                fpr[(cd, c)] = np.array([(test >= t).mean() for t in ths])
        stats_[r] = aggregate(fpr, conds, classes)

    obs = observed()
    names = ('macro_FPR', 'worst_FPR', 'compliance')
    rows = []
    print('\nnull (%d reps): ' % args.reps + '  '.join(
        '%s %.1f [%.1f, %.1f]' % (nm, np.median(stats_[:, i]),
                                  *np.quantile(stats_[:, i], [.025, .975]))
        for i, nm in enumerate(names)))
    for det in DETECTORS:
        line = []
        for i, nm in enumerate(names):
            o = float(obs.loc[det, nm])
            p = float((stats_[:, i] <= o).mean())
            line.append('%s %.1f (p%.0f)' % (nm, o, 100 * p))
            rows.append(dict(detector=det, stat=nm, observed=o,
                             null_median=float(np.median(stats_[:, i])),
                             null_lo=float(np.quantile(stats_[:, i], .025)),
                             null_hi=float(np.quantile(stats_[:, i], .975)),
                             obs_percentile=100 * p, reps=args.reps))
        print('  %-12s ' % det + '  '.join(line))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'ad2_null.csv'), index=False)
    print('\nwrote', OUT)


if __name__ == '__main__':
    main()

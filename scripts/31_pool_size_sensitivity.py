#!/usr/bin/env python3
"""
31_pool_size_sensitivity.py — Does capping the calibration pool at 160 images
per class change anything?

The calibration pool was capped to bound inference cost (3,994 images instead of
19,655 per detector). A cap is only defensible if the capped pool is
interchangeable with the full train-normal split for everything the method reads
out of it. That is an empirical question, so this script answers it directly by
dumping one detector over the FULL pool and comparing, per class:

  * the calibration quantile q(1-alpha) itself — the only statistic the
    threshold rule actually consumes;
  * the shift-severity label assigned to the class, which is what drives the
    Section 9 decomposition;
  * the operating point at K=20 and at the largest K the capped pool supports;
  * whether the capped pool is distributionally distinguishable from the full
    one (two-sample KS).

The comparison is only meaningful if the calibration DRAW is held fixed, so both
sides use `draw_calibration(seed, class)` and differ solely in the pool they draw
from. K can exceed 160 only on the full side, so the shared K values are what the
verdict rests on.

Usage:
    python scripts/31_pool_size_sensitivity.py --model winclip
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from calzsad.config import load_config
from calzsad.data import list_datasets, unique_datasets, load_classes
from calzsad.metrics import has_both
from calzsad.method import (tail_image_score, conformal_threshold)
from calzsad.evaluation import (operating_point, draw_calibration, COMPLIANCE_EPS)

ALPHA = 0.05
SEVERE_MULT = 3.0


def severity(rate, alpha=ALPHA):
    if rate <= alpha:
        return 'conservative'
    return 'mild' if rate < SEVERE_MULT * alpha else 'severe'


def main():
    ap = argparse.ArgumentParser(description='Calibration pool size sensitivity')
    ap.add_argument('--model', default='winclip')
    ap.add_argument('--capped_root', default='dumps_cal')
    ap.add_argument('--full_root', default='dumps_cal_full')
    ap.add_argument('--Ks', default='20,80')
    ap.add_argument('--seeds', type=int, default=8)
    ap.add_argument('--exclude', nargs='*', default=['MVTecAD2', 'VisA'])
    args = ap.parse_args()
    Ks = [int(k) for k in args.Ks.split(',')]

    cfg = load_config()
    dump_dir = os.path.join(cfg['dump_root'], args.model)
    rows = []
    for ds in unique_datasets(list_datasets(dump_dir)):
        if ds in set(args.exclude):
            continue
        cap_dir = os.path.join(args.capped_root, args.model, ds)
        full_dir = os.path.join(args.full_root, args.model, ds)
        if not (os.path.isdir(cap_dir) and os.path.isdir(full_dir)):
            continue
        cap = {p['class_name'].lower(): p
               for p in load_classes(os.path.join(args.capped_root, args.model), ds)}
        full = {p['class_name'].lower(): p
                for p in load_classes(os.path.join(args.full_root, args.model), ds)}
        for c in load_classes(dump_dir, ds, epoch=cfg.get('epoch')):
            k = c['class_name'].lower()
            if k not in cap or k not in full or not has_both(c['img_label']):
                continue
            y = c['img_label']
            s_te = tail_image_score(c['maps'])
            pools = {'capped': tail_image_score(cap[k]['maps']),
                     'full': tail_image_score(full[k]['maps'])}
            r = dict(dataset=ds, class_name=c['class_name'],
                     n_capped=len(pools['capped']), n_full=len(pools['full']))
            neg = s_te[y == 0]
            for tag, pool in pools.items():
                q = float(np.quantile(pool, 1 - ALPHA))
                rate = float((neg >= q).mean())
                r['q_' + tag] = q
                r['exceed_' + tag] = rate
                r['sev_' + tag] = severity(rate)
                for K in Ks:
                    if len(pool) < K:
                        r['fpr_%s_K%d' % (tag, K)] = np.nan
                        r['f1_%s_K%d' % (tag, K)] = np.nan
                        continue
                    ops = []
                    for seed in range(args.seeds):
                        ref = draw_calibration(seed, c['class_name'], len(pool), K)
                        t, _ = conformal_threshold(pool[ref], ALPHA)
                        ops.append(operating_point(s_te, y, t))
                    r['fpr_%s_K%d' % (tag, K)] = float(np.mean([o['fpr'] for o in ops]))
                    r['f1_%s_K%d' % (tag, K)] = float(np.mean([o['f1'] for o in ops]))
            # is the capped pool distributionally distinguishable from the full one?
            r['ks_p'] = float(stats.ks_2samp(pools['capped'], pools['full']).pvalue)
            rows.append(r)

    if not rows:
        print('no class has both a capped and a full calibration dump — run\n'
              '  scripts/23_make_calib_meta.py --cap 0 --name calib-normal-full\n'
              'then dump with --meta calib-normal-full --dump_root dumps_cal_full')
        return
    d = pd.DataFrame(rows)
    rd = cfg['results_dir']
    os.makedirs(rd, exist_ok=True)
    d.to_csv(os.path.join(rd, 'pool_size_sensitivity_%s.csv' % args.model),
             index=False)

    print('== calibration pool: capped vs full (%s, %d classes) ==' % (args.model, len(d)))
    print('   capped %d-%d images/class, full %d-%d images/class\n'
          % (d.n_capped.min(), d.n_capped.max(), d.n_full.min(), d.n_full.max()))

    print('-- 1. the quantile the threshold rule consumes --')
    rel = 100 * (d.q_full - d.q_capped).abs() / d.q_capped.abs().clip(lower=1e-12)
    print('   |q_full - q_capped| / |q_capped|: median %.2f%%, max %.2f%%'
          % (rel.median(), rel.max()))
    w = stats.wilcoxon(d.q_full - d.q_capped)
    print('   paired Wilcoxon on q: p=%.3f (no systematic direction expected)'
          % w.pvalue)

    print('\n-- 2. does the severity label change? --')
    same = (d.sev_capped == d.sev_full)
    print('   unchanged for %d/%d classes' % (same.sum(), len(d)))
    if (~same).any():
        print(d.loc[~same, ['dataset', 'class_name', 'exceed_capped',
                            'exceed_full', 'sev_capped', 'sev_full']]
              .round(3).to_string(index=False))

    print('\n-- 3. operating point --')
    for K in Ks:
        a, b = 'fpr_capped_K%d' % K, 'fpr_full_K%d' % K
        f, g = 'f1_capped_K%d' % K, 'f1_full_K%d' % K
        sub = d[[a, b, f, g]].dropna()
        if not len(sub):
            print('   K=%-3d no class supports it on both sides' % K)
            continue
        pf = stats.wilcoxon(sub[b] - sub[a]).pvalue if len(sub) > 5 else np.nan
        print('   K=%-3d n=%2d  macro FPR %.2f -> %.2f  (Δ%+.2f pts, p=%.3f) | '
              'macro F1 %.2f -> %.2f (Δ%+.2f)'
              % (K, len(sub), 100 * sub[a].mean(), 100 * sub[b].mean(),
                 100 * (sub[b] - sub[a]).mean(), pf,
                 100 * sub[f].mean(), 100 * sub[g].mean(),
                 100 * (sub[g] - sub[f]).mean()))

    print('\n-- 4. is the capped pool distinguishable from the full pool? --')
    nsig = int((d.ks_p < 0.05).sum())
    print('   two-sample KS p<0.05 for %d/%d classes (min p=%.3f)'
          % (nsig, len(d), d.ks_p.min()))
    print('   classes where the cap is not binding (n_full <= 160): %d'
          % int((d.n_full <= 160).sum()))

    print('\nwrote pool_size_sensitivity_%s.csv' % args.model)


if __name__ == '__main__':
    main()

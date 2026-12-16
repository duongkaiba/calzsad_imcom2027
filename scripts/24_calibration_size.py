#!/usr/bin/env python3
"""
24_calibration_size.py — Does more calibration data buy operational reliability?

Two things this fixes relative to reading the K sweep off 21_operational.py:

  1. COMMON CLASS SET. A class whose calibration pool is smaller than K drops
     out, so the class set silently changes across K and K=80 is not comparable
     to K=20. Here every K is evaluated on the classes that support the LARGEST
     K, so the sweep measures calibration size and nothing else.

  2. EXCHANGEABILITY SEVERITY. Conformal FPR control assumes the calibration
     normals and the test normals are exchangeable. Train-normal and test-normal
     images are not guaranteed to be. We measure, per class, how often test
     normals exceed the calibration q(1-alpha) and group by the DIRECTION and
     MAGNITUDE of the deviation, not by a two-sided p-value:

         conservative  exceed_rate <= alpha        (test normals score lower;
                                                    harmless for FPR control)
         mild          alpha < exceed_rate < 3*alpha
         severe        exceed_rate >= 3*alpha      (anti-conservative)

     A two-sided test is the wrong grouping here: it flags conservative classes,
     which are perfectly compliant, together with anti-conservative ones, which
     are the actual failures. Only the severity grouping separates the classes
     that more calibration data can still fix from the ones it cannot.

Usage:
    python scripts/24_calibration_size.py --model winclip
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
from calzsad.method import (tail_image_score, conformal_threshold, min_feasible_alpha, is_feasible)
from calzsad.evaluation import (operating_point, budget_oracle_threshold, COMPLIANCE_EPS, draw_calibration)

ALPHA = 0.05
SHIFT_P = 0.05          # kept only as a reported diagnostic, not as the grouping
SEVERE_MULT = 3.0       # exceed_rate >= SEVERE_MULT * alpha counts as severe


def shift_test(s_cal, s_test_normal, alpha=ALPHA):
    """How often do test normals exceed the calibration q(1-alpha)?

    Returns (two-sided p-value, exceedances, n, exceed_rate, severity).
    `severity` is the grouping used everywhere downstream; the p-value is
    reported for reference only.
    """
    thr = float(np.quantile(s_cal, 1 - alpha))
    k = int((s_test_normal >= thr).sum())
    n = len(s_test_normal)
    if n == 0:
        return np.nan, 0, 0, np.nan, 'unknown'
    rate = k / n
    p = stats.binomtest(k, n, alpha).pvalue
    if rate <= alpha:
        sev = 'conservative'
    elif rate < SEVERE_MULT * alpha:
        sev = 'mild'
    else:
        sev = 'severe'
    return p, k, n, rate, sev


def main():
    ap = argparse.ArgumentParser(description='Calibration size vs reliability')
    ap.add_argument('--model', default='winclip')
    ap.add_argument('--cal_root', default='dumps_cal')
    ap.add_argument('--Ks', default='5,10,20,40,80')
    ap.add_argument('--seeds', type=int, default=8)
    ap.add_argument('--exclude', nargs='*', default=['MVTecAD2'],
                    help='dataset names to leave out; MVTec AD 2 is excluded by '
                         'default because it is reported separately by '
                         'scripts/29_ad2_shift.py (its calibration pool is '
                         'regular-lighting only and much smaller)')
    ap.add_argument('--score', default='top1pct')
    args = ap.parse_args()
    Ks = [int(k) for k in args.Ks.split(',')]

    cfg = load_config()
    dump_dir = os.path.join(cfg['dump_root'], args.model)
    cal_dir = os.path.join(args.cal_root, args.model)
    source = cfg['source_domain']
    targets = [d for d in unique_datasets(list_datasets(dump_dir))
               if d != source and d not in set(args.exclude)]

    # ---- gather every class that has both a calibration pool and a usable test set
    units = []
    for ds in targets:
        if not os.path.isdir(os.path.join(cal_dir, ds)):
            continue
        pool = {p['class_name'].lower(): p for p in load_classes(cal_dir, ds)}
        for c in load_classes(dump_dir, ds):
            p = pool.get(c['class_name'].lower())
            if p is None or not has_both(c['img_label']):
                continue
            s_cal = (tail_image_score(p['maps']) if args.score == 'top1pct'
                     else p['img_score'].astype(np.float32))
            s_te = (tail_image_score(c['maps']) if args.score == 'top1pct'
                    else c['img_score'].astype(np.float32))
            y = c['img_label']
            pv, k, n, rate, sev = shift_test(s_cal, s_te[y == 0])
            units.append(dict(dataset=ds, class_name=c['class_name'],
                              s_cal=s_cal, s_te=s_te, y=y, pool=len(s_cal),
                              shift_p=pv, exceed=k, n_test_normal=n,
                              exceed_rate=rate, severity=sev,
                              shifted=bool(pv < SHIFT_P)))

    Kmax = max(Ks)
    common = [u for u in units if u['pool'] >= Kmax]
    dropped = [u for u in units if u['pool'] < Kmax]
    print('classes with a calibration pool: %d | support K=%d: %d'
          % (len(units), Kmax, len(common)))
    if dropped:
        for u in dropped:
            print('  excluded from the common set: %-8s %-14s pool=%d'
                  % (u['dataset'], u['class_name'], u['pool']))
    for sev in ('severe', 'mild', 'conservative'):
        sel = [u for u in units if u['severity'] == sev]
        print('%-13s %2d/%2d classes%s' % (
            sev, len(sel), len(units),
            (' -> ' + ', '.join('%s/%s(%.0f%%)'
                                % (u['dataset'], u['class_name'],
                                   100 * u['exceed_rate']) for u in sel))
            if sel else ''))

    # ---- sweep K on the common class set
    rows = []
    for K in Ks:
        for seed in range(args.seeds):
            for u in common:
                ref = draw_calibration(seed, u['class_name'], u['pool'], K)
                t, feas = conformal_threshold(u['s_cal'][ref], ALPHA)
                op = operating_point(u['s_te'], u['y'], t)
                tb = budget_oracle_threshold(u['s_te'], u['y'], ALPHA)
                rows.append(dict(
                    K=K, seed=seed, dataset=u['dataset'],
                    class_name=u['class_name'], shifted=u['shifted'],
                    severity=u['severity'], exceed_rate=u['exceed_rate'],
                    feasible=feas, fpr=op['fpr'], f1=op['f1'],
                    recall=op['recall'],
                    f1_oracle=operating_point(u['s_te'], u['y'], tb)['f1']))
    df = pd.DataFrame(rows)
    df['compliant'] = df.fpr <= ALPHA + COMPLIANCE_EPS + 1e-12
    df['abs_err'] = (df.fpr - ALPHA).abs()

    def summarise(g):
        per_seed = g.groupby('seed').agg(
            macro_fpr=('fpr', 'mean'), worst_fpr=('fpr', 'max'),
            std_fpr=('fpr', 'std'), abs_err=('abs_err', 'mean'),
            compliance=('compliant', 'mean'), macro_f1=('f1', 'mean'),
            oracle_f1=('f1_oracle', 'mean'))
        m = per_seed.mean()
        return pd.Series(dict(
            macro_fpr=100 * m.macro_fpr, worst_fpr=100 * m.worst_fpr,
            std_fpr=100 * m.std_fpr, abs_err=100 * m.abs_err,
            compliance=100 * m.compliance, macro_f1=100 * m.macro_f1,
            oracle_gap=100 * (m.oracle_f1 - m.macro_f1),
            compliance_sd=100 * per_seed.compliance.std()))

    print('\n== K sweep on the SAME %d classes (alpha=5%%, eps=%.2f) =='
          % (len(common), COMPLIANCE_EPS))
    out = df.groupby('K').apply(summarise, include_groups=False).round(1)
    out['alpha_min'] = [100 * min_feasible_alpha(k) for k in out.index]
    out['feasible'] = [is_feasible(k, ALPHA) for k in out.index]
    print(out.to_string())

    print('\n== same sweep split by shift severity ==')
    for sev in ('conservative', 'mild', 'severe'):
        sub = df[df.severity == sev]
        if not len(sub):
            print('  %s: no classes' % sev)
            continue
        n = sub.class_name.nunique()
        s = sub.groupby('K').apply(summarise, include_groups=False).round(1)
        print('\n  -- %s, %d classes' % (sev, n))
        print(s[['macro_fpr', 'worst_fpr', 'compliance', 'macro_f1',
                 'oracle_gap']].to_string())

    rd = cfg['results_dir']
    os.makedirs(rd, exist_ok=True)
    out.to_csv(os.path.join(rd, 'calsize_%s.csv' % args.model))
    df.to_csv(os.path.join(rd, 'calsize_perclass_%s.csv' % args.model),
              index=False)
    pd.DataFrame([{k: v for k, v in u.items()
                   if k not in ('s_cal', 's_te', 'y')} for u in units]).to_csv(
        os.path.join(rd, 'exchangeability_%s.csv' % args.model), index=False)
    print('\nwrote calsize_%s.csv, calsize_perclass_%s.csv, '
          'exchangeability_%s.csv' % ((args.model,) * 3))


if __name__ == '__main__':
    main()

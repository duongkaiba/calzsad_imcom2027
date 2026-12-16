#!/usr/bin/env python3
"""
21_operational.py — Operational reliability evaluation (PR revision).

Supersedes the pooled-FPR reporting in 14_fewshot.py. Three changes that can
move the headline numbers:

  1. FPR / F1 are computed PER CLASS then macro-averaged. The threshold is
     calibrated per class, so a pooled FPR can hide a failing class.
  2. The comparator is the budget-constrained empirical oracle
     argmax_t F1(t) s.t. FPR_c(t) <= alpha, not the threshold placed AT
     FPR = alpha. The old rule is one feasible candidate of the new one, but the
     reported gap also changes because F1 is now macro rather than pooled, so
     gaps move in both directions and must not be attributed to the oracle alone.
  3. alpha < 1/(K+1) is marked `feasible=False` instead of silently falling back
     to max(ref). Such rows must not be described as targeting alpha.

Locked before running (see calzsad/method.py and calzsad/evaluation.py): image score = mean of top-1%
pixels, compliance eps = 0.02, decision rule s >= t.

Calibration pool: pass --cal_root dumps_cal to draw the K normals from the
train-normal split (built by scripts/23_make_calib_meta.py). Without it the K
normals are carved out of the test split, which drops classes with few test
normals and shrinks the evaluation pool.

Outputs (no overwrite of v1 files); `_caltrain` suffix when --cal_root is used:
    results/operational_main_<model>.csv        macro rows, all (score,K,alpha)
    results/operational_perclass_<model>.csv    per-class rows at K,alpha primary

Usage:
    python scripts/21_operational.py --model winclip --cal_root dumps_cal
    python scripts/21_operational.py --model aaclip          # legacy test-carve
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
from calzsad.method import (tail_image_score, conformal_threshold, is_feasible, min_feasible_alpha)
from calzsad.evaluation import (operating_point, budget_oracle_threshold, realized_oracle_threshold, recall_ceiling, aggregate_classes, compliance_at, COMPLIANCE_EPS, draw_calibration)

EPS_SENSITIVITY = 0.01
PRIMARY_K = 20
PRIMARY_ALPHA = 0.05


def eval_class(s, y, K, alpha, seed, class_key, want_oracles=True, s_cal=None):
    """One class, one seed: calibrate on K normals, evaluate on the test pool.

    `s_cal` is the train-normal calibration pool (scripts/23_make_calib_meta.py
    + a dumps_cal run). When given, the FULL test split stays available for
    evaluation and no class is dropped for having few test normals. When absent
    we fall back to the legacy behaviour of carving K normals out of the test
    split, which needs `n_test_normals >= K+5` and shrinks the test pool.
    """
    if s_cal is not None:
        if len(s_cal) < K or (y == 1).sum() < 1:
            return None
        ref = draw_calibration(seed, class_key, len(s_cal), K)
        t, feasible = conformal_threshold(s_cal[ref], alpha)
        s_te, y_te = s, y
    else:
        ni = np.where(y == 0)[0]
        if len(ni) < K + 5 or (y == 1).sum() < 1:
            return None
        ref = ni[draw_calibration(seed, class_key, len(ni), K)]
        t, feasible = conformal_threshold(s[ref], alpha)
        keep = np.ones(len(s), bool)
        keep[ref] = False
        s_te, y_te = s[keep], y[keep]
    if not has_both(y_te):
        return None

    row = operating_point(s_te, y_te, t)
    row['feasible'] = feasible
    if want_oracles:
        t_b = budget_oracle_threshold(s_te, y_te, alpha)
        row['f1_budget_oracle'] = operating_point(s_te, y_te, t_b)['f1']
        t_r = realized_oracle_threshold(s_te, y_te, row['fpr'])
        row['f1_realized_oracle'] = operating_point(s_te, y_te, t_r)['f1']
        row['recall_ceiling'] = recall_ceiling(s_te, y_te, alpha)
    return row


def run_config(classes, score_key, K, alpha, seeds, cal_key=None):
    """Macro-aggregate over classes, then average over calibration seeds."""
    per_seed, per_class_last, n_skipped = [], [], 0
    for seed in range(seeds):
        rows = []
        for c in classes:
            r = eval_class(c[score_key], c['img_label'], K, alpha, seed,
                           c['class_name'],
                           s_cal=c.get(cal_key) if cal_key else None)
            if r is None:
                continue
            r['class_name'] = c['class_name']
            r['seed'] = seed
            rows.append(r)
        if not rows:
            return None, []
        agg = aggregate_classes(rows, alpha, eps=COMPLIANCE_EPS)
        agg['compliance_eps01'] = compliance_at(
            [r['fpr'] for r in rows], alpha, EPS_SENSITIVITY)
        agg['feasible'] = bool(all(r['feasible'] for r in rows))
        per_seed.append(agg)
        per_class_last.extend(rows)
    keys = [k for k in per_seed[0] if isinstance(per_seed[0][k], (int, float))]
    out = {}
    for k in keys:
        v = np.array([a[k] for a in per_seed], dtype=float)
        out[k] = float(v.mean())
        out[k + '_std'] = float(v.std(ddof=0))
    out['feasible'] = bool(all(a['feasible'] for a in per_seed))
    out['n_seeds'] = len(per_seed)
    return out, per_class_last


def main():
    ap = argparse.ArgumentParser(description='Operational reliability metrics')
    ap.add_argument('--model', default='aaclip')
    ap.add_argument('--seeds', type=int, default=8)
    ap.add_argument('--Ks', default='5,10,20,40,80')
    ap.add_argument('--alphas', default='0.01,0.025,0.05,0.10')
    ap.add_argument('--scores', default='top1pct,orig')
    ap.add_argument('--exclude', nargs='*', default=['MVTecAD2'],
                    help='dataset names to leave out; MVTec AD 2 is excluded by '
                         'default because it is reported separately by '
                         'scripts/29_ad2_shift.py (its calibration pool is '
                         'regular-lighting only and much smaller)')
    ap.add_argument('--cal_root', default=None,
                    help='dump root holding the train-normal calibration pool '
                         '(e.g. dumps_cal); omit for the legacy test-carve')
    args = ap.parse_args()

    Ks = [int(k) for k in args.Ks.split(',')]
    alphas = [float(a) for a in args.alphas.split(',')]
    score_keys = args.scores.split(',')

    cfg = load_config()
    dump_dir = os.path.join(cfg['dump_root'], args.model)
    epoch = cfg.get('epoch')
    source = cfg['source_domain']
    targets = [d for d in unique_datasets(list_datasets(dump_dir))
               if d != source and d not in set(args.exclude)]

    macro_rows, perclass_rows = [], []
    for ds in targets:
        classes = load_classes(dump_dir, ds, epoch=epoch)
        for c in classes:
            c['orig'] = c['img_score'].astype(np.float32)
            c['top1pct'] = tail_image_score(c['maps'])

        if args.cal_root:
            cal_dir = os.path.join(args.cal_root, args.model)
            try:
                # Detectors disagree on medical class casing (AA-CLIP/WinCLIP
                # write 'Brain', AnomalyCLIP/AdaCLIP write 'brain'), so join on
                # the lowercased name rather than the raw string.
                pool = {p['class_name'].lower(): p
                        for p in load_classes(cal_dir, ds, epoch=None)}
            except FileNotFoundError:
                print('  !! no calibration dumps for %s in %s' % (ds, cal_dir))
                continue
            kept = []
            for c in classes:
                p = pool.get(c['class_name'].lower())
                if p is None:
                    print('  !! no calibration pool for class', c['class_name'])
                    continue
                if int(p['img_label'].sum()) != 0:
                    raise ValueError('calibration pool for %s/%s is not all '
                                     'normal' % (ds, c['class_name']))
                c['cal_orig'] = p['img_score'].astype(np.float32)
                c['cal_top1pct'] = tail_image_score(p['maps'])
                kept.append(c)
            classes = kept
            if not classes:
                continue
        y_all = np.concatenate([c['img_label'] for c in classes])
        if not has_both(y_all):
            print('  skip (single label):', ds)
            continue

        for sk in score_keys:
            for K in Ks:
                for a in alphas:
                    cal_key = ('cal_' + sk) if args.cal_root else None
                    res, pc = run_config(classes, sk, K, a, args.seeds,
                                         cal_key=cal_key)
                    if res is None:
                        continue
                    res.update(dataset=ds, score=sk, K=K, alpha=a,
                               cal_source=('train' if args.cal_root else 'test'),
                               alpha_min=min_feasible_alpha(K),
                               feasible_rule=is_feasible(K, a))
                    macro_rows.append(res)
                    if sk == 'top1pct' and K == PRIMARY_K and a == PRIMARY_ALPHA:
                        for r in pc:
                            r.update(dataset=ds, score=sk, K=K, alpha=a)
                            perclass_rows.append(r)
        print('  done', ds)

    rd = cfg['results_dir']
    os.makedirs(rd, exist_ok=True)
    tag = args.model + ('_caltrain' if args.cal_root else '')
    df = pd.DataFrame(macro_rows)
    df.to_csv(os.path.join(rd, 'operational_main_%s.csv' % tag), index=False)
    pd.DataFrame(perclass_rows).to_csv(
        os.path.join(rd, 'operational_perclass_%s.csv' % tag), index=False)

    # ---- readable summary: primary config, averaged over datasets ----
    print('\n===== %s | K=%d, alpha=%.3f, eps=%.2f (macro over classes) ====='
          % (args.model, PRIMARY_K, PRIMARY_ALPHA, COMPLIANCE_EPS))
    p = df[(df.K == PRIMARY_K) & (df.alpha == PRIMARY_ALPHA)]
    cols = ['macro_fpr', 'worst_fpr', 'macro_abs_fpr_error', 'compliance',
            'macro_f1', 'macro_f1_budget_oracle', 'budget_oracle_gap',
            'realized_oracle_gap', 'pooled_fpr', 'pooled_f1']
    cols = [c for c in cols if c in p.columns]
    print(p.groupby('score')[cols].mean().round(3).to_string())

    print('\n----- feasibility of the K x alpha grid -----')
    g = df[df.score == score_keys[0]].groupby(['K', 'alpha']).agg(
        alpha_min=('alpha_min', 'first'), feasible=('feasible_rule', 'first'),
        macro_fpr=('macro_fpr', 'mean'))
    print(g.round(4).to_string())


if __name__ == '__main__':
    main()

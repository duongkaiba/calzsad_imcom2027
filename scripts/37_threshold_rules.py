#!/usr/bin/env python3
"""
37_threshold_rules.py — Competing threshold rules, and the top-tail ratio sweep.

Two reviewer questions, one pass over the frozen dumps (no detector is re-run).

(1) Is the conformal order statistic the right threshold rule? Five rules are
    calibrated from the SAME K=20 normal draws, per class, per seed, so every
    comparison is paired:

      conformal   the (K,alpha) upper order statistic used by CAL-ZSAD
      gaussian    mu + z_{1-alpha} sigma of the K calibration scores
      empirical   the (1-alpha) sample quantile of the K scores (interpolated)
      pot         peaks-over-threshold: a GPD fitted to the exceedances of the
                  K scores over their 70th percentile, inverted at 1-alpha
      otsu        Otsu's two-class split of the class's UNLABELLED evaluation
                  scores

    `otsu` does not target alpha at all and it reads the evaluation set, which
    the other four never touch. It is a sanity reference for what a
    non-budgeted rule does, not a competitor under the same objective. `pot`
    fits three parameters' worth of tail shape to 6 exceedances at K=20, so its
    row is reported with that limitation attached rather than as a fair test of
    EVT.

    Recall and F1 are REALIZED at each rule's own threshold. The recall ceiling
    is not used for this comparison: it is the same number for every rule.

(2) Does the top-1% read-out depend on the ratio? rho is swept over
    0.1, 0.5, 1, 2, 5 and 10% with the conformal rule held fixed.

Usage:
    python scripts/37_threshold_rules.py --model winclip
    python scripts/37_threshold_rules.py --model all
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from calzsad.config import load_config  # noqa: E402
from calzsad.data import list_datasets, unique_datasets, load_classes  # noqa: E402
from calzsad.metrics import has_both  # noqa: E402
from calzsad.method import (tail_image_score, conformal_threshold)
from calzsad.evaluation import (operating_point, recall_ceiling, draw_calibration)

OUT = os.path.join(load_config()['results_dir'], 'reviewer_response')
DETECTORS = ['winclip', 'anomalyclip', 'adaclip', 'aaclip']
K, ALPHA, SEEDS = 20, 0.05, 8
EPS = 0.02
RATIOS = (0.001, 0.005, 0.01, 0.02, 0.05, 0.10)
POT_TAIL = 0.70            # exceedances above this quantile feed the GPD fit
RULES = ('conformal', 'gaussian', 'empirical', 'pot', 'otsu')
CHUNK = 512                # rows per tail-score pass, to bound peak memory


def tail_scores(maps, ratio):
    """tail_image_score in row chunks; identical result, bounded memory."""
    return np.concatenate([tail_image_score(maps[i:i + CHUNK], ratio)
                           for i in range(0, len(maps), CHUNK)])


# ------------------------------------------------------------------ rules ----

def t_gaussian(ref, alpha):
    return float(ref.mean() + stats.norm.ppf(1 - alpha) * ref.std(ddof=1))


def t_empirical(ref, alpha):
    return float(np.quantile(ref, 1 - alpha))


def t_pot(ref, alpha, tail=POT_TAIL):
    """GPD inversion at 1-alpha. Returns (threshold, degenerate_flag)."""
    n = len(ref)
    u = float(np.quantile(ref, tail))
    ex = ref[ref > u] - u
    if len(ex) < 3:
        return float(ref.max()), True
    try:
        xi, _, sigma = stats.genpareto.fit(ex, floc=0.0)
    except Exception:
        return float(ref.max()), True
    if not np.isfinite(xi) or not np.isfinite(sigma) or sigma <= 0:
        return float(ref.max()), True
    r = n * alpha / len(ex)                 # target exceedance prob within tail
    if abs(xi) < 1e-6:
        t = u + sigma * np.log(1.0 / r)
    else:
        t = u + (sigma / xi) * (r ** (-xi) - 1.0)
    if xi < 0:                               # GPD has a finite upper endpoint
        t = min(t, u - sigma / xi)
    if not np.isfinite(t):
        return float(ref.max()), True
    return float(t), False


def t_otsu(scores, nbins=256):
    """Otsu's threshold on a 1-D score sample (unlabelled)."""
    s = np.asarray(scores, float)
    lo, hi = s.min(), s.max()
    if not np.isfinite(lo) or hi <= lo:
        return float(hi)
    hist, edges = np.histogram(s, bins=nbins, range=(lo, hi))
    p = hist / hist.sum()
    centers = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(p)
    w1 = 1.0 - w0
    m0 = np.cumsum(p * centers) / np.clip(w0, 1e-12, None)
    mt = float((p * centers).sum())
    m1 = (mt - np.cumsum(p * centers)) / np.clip(w1, 1e-12, None)
    var_b = w0 * w1 * (m0 - m1) ** 2
    var_b[~np.isfinite(var_b)] = -np.inf
    return float(centers[int(np.argmax(var_b))])


# ------------------------------------------------------------ aggregation ----

def aggregate(per_class, alpha=ALPHA, eps=EPS):
    """The manuscript's aggregation: within (seed, dataset), then over seeds,
    then class-count weighting across datasets; `worst` is a maximum."""
    d = pd.DataFrame(per_class)
    by = d.groupby(['dataset', 'seed']).agg(
        macro_fpr=('fpr', 'mean'), worst_fpr=('fpr', 'max'),
        macro_f1=('f1', 'mean'), macro_recall=('recall', 'mean'),
        n_classes=('fpr', 'size'))
    by['compliance'] = d.assign(ok=d.fpr <= alpha + eps + 1e-12) \
        .groupby(['dataset', 'seed']).ok.mean()
    ds = by.groupby('dataset').mean()
    w = ds.n_classes.to_numpy(float)
    out = {}
    for col in ('macro_fpr', 'macro_f1', 'macro_recall', 'compliance'):
        out[col] = float(100 * (ds[col].to_numpy(float) * w).sum() / w.sum())
    out['worst_fpr'] = float(100 * ds.worst_fpr.max())
    out['n_classes'] = int(w.sum())
    return out


# ----------------------------------------------------------------- driver ----

def run_model(model, cfg, cal_root, exclude):
    dump_dir = os.path.join(cfg['dump_root'], model)
    cal_dir = os.path.join(cal_root, model)
    epoch = cfg.get('epoch')
    targets = [d for d in unique_datasets(list_datasets(dump_dir))
               if d != cfg['source_domain'] and d not in exclude]

    rule_rows, rho_rows, pot_bad, n_draws = [], [], 0, 0
    for ds in targets:
        classes = load_classes(dump_dir, ds, epoch=epoch)
        try:
            pool = {p['class_name'].lower(): p
                    for p in load_classes(cal_dir, ds, epoch=None)}
        except FileNotFoundError:
            print('  !! no calibration dumps for', ds)
            continue
        for c in classes:
            p = pool.get(c['class_name'].lower())
            if p is None or not has_both(c['img_label']):
                continue
            if int(p['img_label'].sum()) != 0:
                raise ValueError('calibration pool not all normal: %s' % ds)
            y = c['img_label']
            s_te = {r: tail_scores(c['maps'], r) for r in RATIOS}
            s_ca = {r: tail_scores(p['maps'], r) for r in RATIOS}
            key = dict(dataset=ds, class_name=c['class_name'])

            for r in RATIOS:
                ceil = recall_ceiling(s_te[r], y, ALPHA)
                for seed in range(SEEDS):
                    idx = draw_calibration(seed, c['class_name'],
                                           len(s_ca[r]), K)
                    t, _ = conformal_threshold(s_ca[r][idx], ALPHA)
                    op = operating_point(s_te[r], y, t)
                    rho_rows.append(dict(model=model, ratio=r, seed=seed,
                                         recall_ceiling=ceil, **key,
                                         **{k: op[k] for k in
                                            ('fpr', 'f1', 'recall',
                                             'precision')}))

            ref_all = s_ca[0.01]
            for seed in range(SEEDS):
                ref = ref_all[draw_calibration(seed, c['class_name'],
                                               len(ref_all), K)]
                n_draws += 1
                ths = {}
                ths['conformal'] = conformal_threshold(ref, ALPHA)[0]
                ths['gaussian'] = t_gaussian(ref, ALPHA)
                ths['empirical'] = t_empirical(ref, ALPHA)
                tp, bad = t_pot(ref, ALPHA)
                pot_bad += bad
                ths['pot'] = tp
                ths['otsu'] = t_otsu(s_te[0.01])
                for rule, t in ths.items():
                    op = operating_point(s_te[0.01], y, t)
                    rule_rows.append(dict(model=model, rule=rule, seed=seed,
                                          **key,
                                          **{k: op[k] for k in
                                             ('fpr', 'f1', 'recall',
                                              'precision', 'threshold')}))
            c['maps'] = None
            p['maps'] = None
        print('  done', ds)
    print('  POT degenerate fits: %d / %d draws' % (pot_bad, n_draws))
    return pd.DataFrame(rule_rows), pd.DataFrame(rho_rows), pot_bad, n_draws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='all')
    ap.add_argument('--cal_root', default='dumps_cal_full')
    ap.add_argument('--exclude', nargs='*', default=['MVTecAD2'])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    cfg = load_config()
    models = DETECTORS if args.model == 'all' else [args.model]

    rules, rhos, summary, rho_summary = [], [], [], []
    for m in models:
        print('==', m)
        rr, rh, bad, nd = run_model(m, cfg, args.cal_root, set(args.exclude))
        rules.append(rr)
        rhos.append(rh)
        for rule in RULES:
            s = aggregate(rr[rr.rule == rule].to_dict('records'))
            s.update(model=m, rule=rule,
                     pot_degenerate=(bad if rule == 'pot' else 0),
                     n_draws=nd)
            summary.append(s)
        for r in RATIOS:
            sub = rh[rh.ratio == r]
            s = aggregate(sub.to_dict('records'))
            s['recall_ceiling'] = float(100 * sub.groupby(
                ['dataset', 'class_name']).recall_ceiling.first().mean())
            s.update(model=m, ratio=r)
            rho_summary.append(s)

    pd.concat(rules).to_csv(os.path.join(OUT, 'threshold_rules_perclass.csv'),
                            index=False)
    pd.concat(rhos).to_csv(os.path.join(OUT, 'rho_sweep_perclass.csv'),
                           index=False)
    sm = pd.DataFrame(summary)
    rs = pd.DataFrame(rho_summary)
    sm.to_csv(os.path.join(OUT, 'threshold_rules_summary.csv'), index=False)
    rs.to_csv(os.path.join(OUT, 'rho_sweep_summary.csv'), index=False)

    cols = ['macro_fpr', 'worst_fpr', 'compliance', 'macro_recall', 'macro_f1']
    print('\n===== threshold rules (K=20, alpha=5%, eps=.02) =====')
    print(sm.set_index(['model', 'rule'])[cols].round(1).to_string())
    print('\n===== top-tail ratio sweep (conformal rule) =====')
    print(rs.set_index(['model', 'ratio'])[cols + ['recall_ceiling']]
          .round(1).to_string())
    print('\nwrote', OUT)


if __name__ == '__main__':
    main()

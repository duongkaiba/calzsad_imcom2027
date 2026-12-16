#!/usr/bin/env python3
"""
35_finite_sample_null.py — How much of the class-wise dispersion is noise?

Reviewer question: macro FPR sits at the 5% budget but the worst class reaches
19-32% and only 62-72% of classes comply. Is that a real per-class calibration
failure, or is it what a *perfectly* calibrated method would still look like
when each class is scored on 12 to 1041 normal evaluation images?

Two nulls, both evaluated with the SAME aggregation the paper uses.

  NULL A  fixed true FPR = alpha. The threshold is exact and non-random, so the
          only randomness is the test-set estimate: FP_c ~ Bin(n_neg_c, alpha).
          The 8 calibration seeds share one test split and the threshold does
          not move, so a class draws ONE binomial that all 8 seeds see. The
          variant that redraws per seed (A-indep) is reported for contrast; it
          is the wrong structure but it is what an analysis that treats the 8
          seeds as independent samples would assume.

  NULL B  exact CAL-ZSAD null under perfect exchangeability. Pool and test
          normals are iid from one distribution (only ranks matter, so U(0,1)),
          the pool has the class's real size, each seed draws K without
          replacement from that pool and takes the conformal order statistic.
          This adds calibration-draw variance and the correlation induced by 8
          overlapping draws from one pool.

Nothing here re-runs a detector; it resamples the frozen per-class geometry
(n_neg, pool size, class-to-dataset map) from results/frozen_image_level/.

Usage:
    python scripts/35_finite_sample_null.py --reps 4000
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lib.operational import conformal_threshold  # noqa: E402

FROZEN = os.path.join(os.path.dirname(__file__), '..', 'results', 'paper',
                      'frozen_image_level')
OUT = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'results',
                   'reviewer_response')
DETECTORS = ['winclip', 'anomalyclip', 'adaclip', 'aaclip']
K = 20
ALPHA = 0.05
EPS = (0.02, 0.01)
SEEDS = 8
SEVERE_MULT = 3.0
# fixed per-null stream ids: hash() is salted per process, so it cannot seed
NULL_ID = {'A': 1, 'A-indep': 2, 'B': 3}


# --------------------------------------------------------- paper aggregation --

def aggregate(fpr, ds_index, n_ds):
    """Reproduce the manuscript's aggregation exactly.

    `fpr` is (n_seed, n_class). Per (seed, dataset): macro = mean over classes,
    worst = max over classes, compliance = fraction within alpha+eps. Average
    over seeds, then combine datasets: macro/compliance weighted by class
    count, worst = the maximum over datasets. `worst FPR` is therefore a
    within-dataset maximum averaged over seeds, not a global maximum.
    """
    out = {}
    macro_d, comp_d = np.zeros(n_ds), {e: np.zeros(n_ds) for e in EPS}
    worst_d, w = np.zeros(n_ds), np.zeros(n_ds)
    for d in range(n_ds):
        sel = ds_index == d
        w[d] = sel.sum()
        f = fpr[:, sel]                      # (n_seed, n_class_in_dataset)
        macro_d[d] = f.mean(1).mean()
        worst_d[d] = f.max(1).mean()
        for e in EPS:
            comp_d[e][d] = (f <= ALPHA + e + 1e-12).mean(1).mean()
    out['macro_fpr'] = 100 * (macro_d * w).sum() / w.sum()
    out['worst_fpr'] = 100 * worst_d.max()
    for e in EPS:
        out['compliance_%g' % e] = 100 * (comp_d[e] * w).sum() / w.sum()
    return out


def load_geometry(det):
    """Per-class (dataset, n_neg, pool size) and the observed FPR matrix."""
    pc = pd.read_csv(os.path.join(FROZEN,
                                  'operational_perclass_%s_caltrain.csv' % det))
    pc = pc[(pc.K == K) & (pc.alpha == ALPHA) & (pc.score == 'top1pct')]
    ex = pd.read_csv(os.path.join(FROZEN, 'exchangeability_%s.csv' % det))
    ex['key'] = ex.dataset + '/' + ex.class_name.str.lower()
    pool = dict(zip(ex.key, ex['pool']))
    n_test_normal = dict(zip(ex.key, ex['n_test_normal']))

    pc['key'] = pc.dataset + '/' + pc.class_name.astype(str).str.lower()
    keys = sorted(pc.key.unique())
    piv = pc.pivot_table(index='seed', columns='key', values='fpr')[keys]
    nneg = pc.groupby('key').n_neg.agg(['min', 'max'])
    assert (nneg['min'] == nneg['max']).all(), 'n_neg moves across seeds'
    g = pd.DataFrame(dict(
        key=keys,
        dataset=[k.split('/')[0] for k in keys],
        n_neg=[int(nneg.loc[k, 'min']) for k in keys],
        pool=[int(pool[k]) for k in keys],
        n_test_normal=[int(n_test_normal[k]) for k in keys],
    ))
    return g, piv.to_numpy(float), pc


def simulate(g, rng, reps, mode):
    """Return (reps, n_seed, n_class) FPR draws under the requested null."""
    n_c = len(g)
    out = np.empty((reps, SEEDS, n_c))
    for j, row in enumerate(g.itertuples()):
        n = row.n_neg
        if mode == 'A':                      # one binomial per class, shared
            fp = rng.binomial(n, ALPHA, size=reps) / n
            out[:, :, j] = fp[:, None]
        elif mode == 'A-indep':              # redrawn per seed (wrong structure)
            out[:, :, j] = rng.binomial(n, ALPHA, size=(reps, SEEDS)) / n
        elif mode == 'B':
            npool = row.pool
            for r in range(reps):
                pool = rng.random(npool)
                test = rng.random(n)
                ts = np.sort(pool)
                for s in range(SEEDS):
                    ref = ts[rng.choice(npool, K, replace=False)]
                    t, _ = conformal_threshold(ref, ALPHA)
                    out[r, s, j] = (test >= t).mean()
        else:
            raise ValueError(mode)
    return out


def pct_of(null_vals, obs):
    """Percentile of `obs` in the null distribution, in percent."""
    return 100.0 * float((np.asarray(null_vals) <= obs).mean())


def severity_null(g, rng, reps):
    """Expected conservative / mild / severe counts under exchangeability.

    The manuscript's diagnostic compares the FULL calibration pool's
    q_{1-alpha} against the class's normal evaluation images, so the null is
    the same construction with iid scores and the real pool / test sizes.
    """
    counts = np.zeros((reps, 3), int)
    rates = np.zeros((reps, len(g)))
    for r in range(reps):
        for j, row in enumerate(g.itertuples()):
            pool = rng.random(row.pool)
            test = rng.random(row.n_test_normal)
            thr = float(np.quantile(pool, 1 - ALPHA))
            rate = float((test >= thr).mean())
            rates[r, j] = rate
            counts[r, 0 if rate <= ALPHA else
                   (1 if rate < SEVERE_MULT * ALPHA else 2)] += 1
    return counts, rates


def variance_decomposition(fpr, g):
    """Split Var(FPR) on the VARIANCE scale, not the SD scale.

    fpr is (n_seed, n_class) with the test split fixed within a class, so:
      V_cal    within-class variance across seeds  (threshold moves, test fixed)
      V_betw   variance of the seed-mean across classes
                 = V_persistent + V_test + V_cal / n_seed_eff
      V_test   binomial variance of the FPR estimate at the class's own rate,
                 mean_c pbar_c (1 - pbar_c) / n_neg_c
      V_persist = V_betw - V_test - V_cal / n_seed   (floored at 0)
    """
    pbar = fpr.mean(0)
    v_cal = float(fpr.var(0, ddof=1).mean())
    v_betw = float(pbar.var(ddof=1))
    n = g.n_neg.to_numpy(float)
    v_test = float(np.mean(pbar * (1 - pbar) / n))
    v_persist = max(v_betw - v_test - v_cal / SEEDS, 0.0)
    v_total = float(fpr.var(ddof=1))
    return dict(sd_total=100 * np.sqrt(v_total),
                sd_cal=100 * np.sqrt(v_cal),
                sd_between_observed=100 * np.sqrt(v_betw),
                sd_test_estimation=100 * np.sqrt(v_test),
                sd_persistent=100 * np.sqrt(v_persist),
                share_persistent_of_between=(100 * v_persist / v_betw
                                             if v_betw > 0 else float('nan')))


def draw_variance_large_n(pc, min_n=100):
    """Calibration-draw variability on the classes with a large test split.

    On a class with hundreds of normal evaluation images the binomial noise of
    the FPR estimate is small, so whatever spread remains across the 8
    calibration draws is threshold variance, not evaluation-set noise. This is
    the one measurement in the study that separates the two sources without a
    model: the test split is FIXED within a class, so the only thing that moves
    between draws is which K normals were sampled.
    """
    d = pc[pc.n_neg >= min_n]
    rows = []
    for key, g in d.groupby('key'):
        n = int(g.n_neg.iloc[0])
        p = float(g.fpr.mean())
        sd = float(g.fpr.std(ddof=1))
        sd_bin = float(np.sqrt(p * (1 - p) / n))
        rows.append(dict(key=key, n_neg=n, mean_fpr=100 * p,
                         sd_across_draws=100 * sd, sd_binomial=100 * sd_bin,
                         ratio=sd / sd_bin if sd_bin > 0 else float('nan'),
                         min_fpr=100 * g.fpr.min(), max_fpr=100 * g.fpr.max()))
    return pd.DataFrame(rows)


def clopper_pearson(k, n, conf=0.95):
    lo = 0.0 if k == 0 else stats.beta.ppf((1 - conf) / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - (1 - conf) / 2, k + 1, n - k)
    return float(lo), float(hi)


def cp_audit(pc, eps=0.02):
    """Clopper-Pearson on the correct unit: ONE deployment draw.

    A draw is (class, seed): FP out of n_neg normal evaluation images at one
    threshold. The 8 seeds of a class re-use the same test images, so they are
    not 8 independent binomial samples and must not be pooled into one interval
    with n = 8 * n_neg. Reported here: the fraction of draws whose 95% lower
    bound exceeds alpha+eps, and, per class, how many of its 8 draws do.
    """
    d = pc.copy()
    lohi = [clopper_pearson(int(r.fp), int(r.n_neg)) for r in d.itertuples()]
    d['cp_lo'], d['cp_hi'] = [x[0] for x in lohi], [x[1] for x in lohi]
    d['sig'] = d.cp_lo > ALPHA + eps + 1e-12
    d['point_violate'] = d.fpr > ALPHA + eps + 1e-12
    per_class = d.groupby('key').agg(
        n_neg=('n_neg', 'first'), mean_fpr=('fpr', 'mean'),
        draws_violating=('point_violate', 'sum'), draws_sig=('sig', 'sum'))
    return d, per_class


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=4000)
    ap.add_argument('--reps_b', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    rows, sev_rows, var_rows, cp_rows, pcls_rows = [], [], [], [], []
    big_rows = []
    for det in DETECTORS:
        g, fpr, pc = load_geometry(det)
        ds_index = pd.factorize(g.dataset)[0]
        n_ds = ds_index.max() + 1
        obs = aggregate(fpr, ds_index, n_ds)
        print('\n== %s ==  %d classes, %d datasets, n_neg %d..%d (median %d)'
              % (det, len(g), n_ds, g.n_neg.min(), g.n_neg.max(),
                 int(g.n_neg.median())))
        print('   observed: ' + '  '.join('%s=%.1f' % (k, v)
                                          for k, v in obs.items()))

        for mode, reps in (('A', args.reps), ('A-indep', args.reps),
                           ('B', args.reps_b)):
            rng = np.random.default_rng([args.seed, NULL_ID[mode],
                                         DETECTORS.index(det)])
            sim = simulate(g, rng, reps, mode)
            stat = {k: np.array([aggregate(sim[r], ds_index, n_ds)[k]
                                 for r in range(reps)])
                    for k in obs}
            for k, v in stat.items():
                rows.append(dict(
                    detector=det, null=mode, stat=k, observed=obs[k],
                    null_median=float(np.median(v)),
                    null_lo=float(np.quantile(v, 0.025)),
                    null_hi=float(np.quantile(v, 0.975)),
                    obs_percentile=pct_of(v, obs[k]), reps=reps))
            print('   null %-8s ' % mode + '  '.join(
                '%s %.1f [%.1f,%.1f] p%.0f' % (
                    k, np.median(v), np.quantile(v, .025),
                    np.quantile(v, .975), pct_of(v, obs[k]))
                for k, v in stat.items()))

        rng = np.random.default_rng([args.seed + 7, DETECTORS.index(det)])
        cnt, _ = severity_null(g, rng, args.reps_b)
        ex = pd.read_csv(os.path.join(FROZEN, 'exchangeability_%s.csv' % det))
        ex['key'] = ex.dataset + '/' + ex.class_name.str.lower()
        ex = ex[ex.key.isin(set(g.key))]
        obs_sev = {n: int((ex.severity == n).sum())
                   for n in ('conservative', 'mild', 'severe')}
        for i, name in enumerate(('conservative', 'mild', 'severe')):
            sev_rows.append(dict(
                detector=det, group=name, observed=obs_sev[name],
                null_median=float(np.median(cnt[:, i])),
                null_lo=float(np.quantile(cnt[:, i], 0.025)),
                null_hi=float(np.quantile(cnt[:, i], 0.975)),
                p_at_least_observed=float((cnt[:, i] >= obs_sev[name]).mean()),
                p_at_most_observed=float((cnt[:, i] <= obs_sev[name]).mean())))
        print('   severity observed: ' + '  '.join(
            '%s=%d' % (k, v) for k, v in obs_sev.items()))
        print('   severity null (counts of %d classes): cons %.1f [%.0f,%.0f]'
              '  mild %.1f [%.0f,%.0f]  severe %.1f [%.0f,%.0f]'
              % (len(g),
                 np.median(cnt[:, 0]), *np.quantile(cnt[:, 0], [.025, .975]),
                 np.median(cnt[:, 1]), *np.quantile(cnt[:, 1], [.025, .975]),
                 np.median(cnt[:, 2]), *np.quantile(cnt[:, 2], [.025, .975])))
        np.save(os.path.join(OUT, 'severity_null_counts_%s.npy' % det), cnt)

        b = draw_variance_large_n(pc)
        b['detector'] = det
        big_rows.append(b)
        print('   large-n classes (n_neg >= 100, %d of them): SD across '
              'calibration draws %.2f vs binomial %.2f points (%.1fx); '
              'per-draw FPR spans %.1f to %.1f'
              % (b.key.nunique(), b.sd_across_draws.mean(),
                 b.sd_binomial.mean(),
                 (b.sd_across_draws / b.sd_binomial.clip(1e-9)).mean(),
                 b.min_fpr.min(), b.max_fpr.max()))

        v = variance_decomposition(fpr, g)
        v['detector'] = det
        var_rows.append(v)
        print('   variance (SD in FPR points): total %.2f | cal %.2f | '
              'between-obs %.2f | test-est %.2f | persistent %.2f '
              '(%.0f%% of between-class variance)'
              % (v['sd_total'], v['sd_cal'], v['sd_between_observed'],
                 v['sd_test_estimation'], v['sd_persistent'],
                 v['share_persistent_of_between']))

        for eps in EPS:
            d, per_class = cp_audit(pc, eps)
            cp_rows.append(dict(
                detector=det, eps=eps, n_draws=len(d),
                draws_point_violating=int(d.point_violate.sum()),
                draws_significant=int(d.sig.sum()),
                classes_any_point_violation=int(
                    (per_class.draws_violating > 0).sum()),
                classes_majority_point_violation=int(
                    (per_class.draws_violating >= 5).sum()),
                classes_any_significant=int((per_class.draws_sig > 0).sum()),
                classes_majority_significant=int(
                    (per_class.draws_sig >= 5).sum())))
            if eps == 0.02:
                pcl = per_class.reset_index()
                pcl['detector'] = det
                pcls_rows.append(pcl)
        c = cp_rows[-2]
        print('   Clopper-Pearson per draw (eps=.02): %d/%d draws violate the '
              'point estimate, %d are significant; classes with any '
              'significant draw %d, with a majority %d'
              % (c['draws_point_violating'], c['n_draws'],
                 c['draws_significant'], c['classes_any_significant'],
                 c['classes_majority_significant']))

    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'null_summary.csv'), index=False)
    pd.DataFrame(sev_rows).to_csv(os.path.join(OUT, 'null_severity.csv'),
                                  index=False)
    pd.DataFrame(var_rows).to_csv(os.path.join(OUT, 'variance_decomposition.csv'),
                                  index=False)
    pd.DataFrame(cp_rows).to_csv(os.path.join(OUT, 'clopper_pearson_audit.csv'),
                                 index=False)
    pd.concat(pcls_rows).to_csv(os.path.join(OUT, 'clopper_pearson_perclass.csv'),
                                index=False)
    big = pd.concat(big_rows)
    big.to_csv(os.path.join(OUT, 'draw_variance_large_n.csv'), index=False)
    print('\nlarge-n pooled over the four detectors (%d cells): SD across '
          'draws %.2f, binomial %.2f, ratio %.1fx'
          % (len(big), big.sd_across_draws.mean(), big.sd_binomial.mean(),
             (big.sd_across_draws / big.sd_binomial.clip(1e-9)).mean()))
    print('\nwrote', OUT)


if __name__ == '__main__':
    main()

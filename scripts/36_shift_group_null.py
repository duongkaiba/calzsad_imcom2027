#!/usr/bin/env python3
"""
36_shift_group_null.py — Is the variance-vs-bias stratification a null artefact?

Section VI-C groups classes by a score-shift diagnostic (how often a normal
evaluation image exceeds the calibration pool's q_{1-alpha}) and reports that
compliance rises with K for the conservative group and collapses for the severe
group, with Spearman rho = -0.477 between shift magnitude and
Delta-compliance(K=20 -> K=80).

The grouping variable and the outcome are measured on the SAME finite set of
normal evaluation images, so a class labelled severe purely by test-set noise
has, by construction, a high exceed rate that a larger K cannot fix: as K grows
the threshold converges to the pool quantile and the class's FPR converges to
its own (unlucky) empirical exceed rate. That mechanism needs no distribution
shift at all. This script measures how much of the reported stratification it
produces.

Null: perfect exchangeability. Pool and normal evaluation scores are iid from
one distribution, with the real pool size and the real number of normal
evaluation images per class; four independent detectors over the same 25-class
geometry give the 100 observations the manuscript's clustered Spearman uses.

Usage:
    python scripts/36_shift_group_null.py --reps 400
"""
import argparse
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
ALPHA, EPS, SEEDS = 0.05, 0.02, 8
KS = (20, 80)
SEVERE_MULT = 3.0
GROUPS = ('conservative', 'mild', 'severe')


def severity(rate):
    """Manuscript grouping. The boundary is applied the way the printed group
    means were computed: a rate of exactly 3*alpha counts as severe, which puts
    two classes in `severe` that the frozen `severity` column calls `mild`
    (3/20 in double precision is just below 3*0.05). Direction and magnitude of
    every conclusion are the same either way; this variant is used so observed
    and null are grouped identically."""
    if rate <= ALPHA + 1e-12:
        return 'conservative'
    return 'mild' if rate < SEVERE_MULT * ALPHA - 1e-9 else 'severe'


def geometry():
    """The 25-class subset that supports K=80, with pool and test-normal sizes."""
    cs = pd.read_csv(os.path.join(FROZEN, 'calsize_perclass_winclip.csv'))
    keys = sorted(set(cs.dataset + '/' + cs.class_name.astype(str).str.lower()))
    ex = pd.read_csv(os.path.join(FROZEN, 'exchangeability_winclip.csv'))
    ex['key'] = ex.dataset + '/' + ex.class_name.str.lower()
    ex = ex.set_index('key').loc[keys]
    return pd.DataFrame(dict(key=keys, pool=ex['pool'].to_numpy(int),
                             n_test=ex['n_test_normal'].to_numpy(int)))


def observed():
    """Group means of Delta-compliance and the pooled Spearman, from the CSVs.

    `shift_vs_dcompliance_pairs.csv` is the frozen artefact the manuscript's
    rho and group means are computed from: 100 (detector, class) pairs over the
    25-class K=80 subset, `exceed` in percent. Severity is re-derived from that
    rate with the same rule the null uses, so observed and null are comparable.
    """
    d = pd.read_csv(os.path.join(FROZEN, 'shift_vs_dcompliance_pairs.csv'))
    d['rate'] = d.exceed / 100.0
    d['sev'] = d.rate.map(severity)
    d = d.rename(columns={'d_compliance': 'dcomp'})
    rho = stats.spearmanr(d.rate, d.dcomp).statistic
    means = {s: float(d[d.sev == s].dcomp.mean()) for s in GROUPS}
    counts = {s: int((d.sev == s).sum()) for s in GROUPS}
    return d, rho, means, counts


def one_replicate(geo, rng):
    """One 4-detector null draw: per class rate, severity and Delta-compliance."""
    out = []
    for _ in DETECTORS:
        for row in geo.itertuples():
            pool = rng.random(row.pool)
            test = rng.random(row.n_test)
            rate = float((test >= float(np.quantile(pool, 1 - ALPHA))).mean())
            comp = {}
            ts = np.sort(pool)
            for K in KS:
                c = 0
                for _s in range(SEEDS):
                    ref = ts[rng.choice(row.pool, K, replace=False)]
                    t, _ = conformal_threshold(ref, ALPHA)
                    c += float((test >= t).mean()) <= ALPHA + EPS + 1e-12
                comp[K] = c / SEEDS
            out.append((rate, severity(rate),
                        100 * (comp[KS[1]] - comp[KS[0]])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=400)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    geo = geometry()
    d_obs, rho_obs, means_obs, counts_obs = observed()
    print('observed  rho = %+.3f | mean dcompliance: %s | n per group: %s'
          % (rho_obs, {k: round(v, 1) for k, v in means_obs.items()},
             counts_obs))

    rng = np.random.default_rng(args.seed)
    rhos, means, counts = [], {g: [] for g in GROUPS}, {g: [] for g in GROUPS}
    for r in range(args.reps):
        rec = one_replicate(geo, rng)
        rate = np.array([x[0] for x in rec])
        sev = np.array([x[1] for x in rec])
        dc = np.array([x[2] for x in rec])
        rhos.append(stats.spearmanr(rate, dc).statistic)
        for g in GROUPS:
            sel = sev == g
            counts[g].append(int(sel.sum()))
            means[g].append(float(dc[sel].mean()) if sel.any() else np.nan)
    rhos = np.array(rhos)
    print('null      rho = %+.3f  95%% [%+.3f, %+.3f]   P(null <= observed) '
          '= %.3f' % (np.median(rhos), np.quantile(rhos, 0.025),
                      np.quantile(rhos, 0.975), float((rhos <= rho_obs).mean())))
    rows = [dict(quantity='spearman_rho', observed=rho_obs,
                 null_median=float(np.median(rhos)),
                 null_lo=float(np.quantile(rhos, 0.025)),
                 null_hi=float(np.quantile(rhos, 0.975)),
                 p_null_le_observed=float((rhos <= rho_obs).mean()),
                 reps=args.reps)]
    for g in GROUPS:
        m = np.array(means[g], float)
        m = m[~np.isnan(m)]
        c = np.array(counts[g], float)
        print('  %-13s dcompliance observed %+6.1f | null %+6.1f '
              '95%% [%+.1f, %+.1f]  P(null <= obs) = %.3f | n_obs %d, '
              'null n %.1f [%.0f, %.0f]'
              % (g, means_obs[g], np.median(m), np.quantile(m, 0.025),
                 np.quantile(m, 0.975), float((m <= means_obs[g]).mean()),
                 counts_obs[g], np.median(c), *np.quantile(c, [.025, .975])))
        rows.append(dict(quantity='dcompliance_' + g, observed=means_obs[g],
                         null_median=float(np.median(m)),
                         null_lo=float(np.quantile(m, 0.025)),
                         null_hi=float(np.quantile(m, 0.975)),
                         p_null_le_observed=float((m <= means_obs[g]).mean()),
                         observed_n=counts_obs[g],
                         null_n_median=float(np.median(c)), reps=args.reps))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'shift_group_null.csv'),
                              index=False)
    np.save(os.path.join(OUT, 'shift_group_null_rho.npy'), rhos)
    print('\nwrote', OUT)


if __name__ == '__main__':
    main()

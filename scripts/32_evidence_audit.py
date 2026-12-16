#!/usr/bin/env python3
"""
32_evidence_audit.py — the three reviewer-critical checks, before the
image-level evidence package is frozen.

**1. Oracle-gap fairness.** The paper's own rule is that an oracle gap is only
interpretable where the method respects the budget. But the headline gap is an
average over deployment draws whose compliance rate is only 62-72%, so the
average silently mixes draws where the gap means what it says with draws where
the method "wins" by overspending the budget. This splits both gaps by
compliance and asks whether the headline range survives on the compliant subset.

The unit is a deployment draw = one (class, seed): one calibration set drawn for
one class is exactly one deployment. A per-class view is reported alongside,
where a class counts as compliant if its mean realized FPR clears the tolerance.

**2. MVTec AD 2 condition audit.** States the total number of encoded lighting
conditions, how many images each carries, which are retained, and the numeric
reason `shift_4` is dropped, so the exclusion is a stated rule rather than a
choice made after seeing results.

**3. Spearman robustness.** The association between shift magnitude and the
change in compliance from K=20 to K=80 was quoted from a naive Spearman over
detector x class pairs. Those pairs are not independent: the same 27 classes are
measured by all four detectors, so the effective sample size is closer to the
number of classes than to the number of pairs, and the naive p-value is
anti-conservative. Reported here instead:
  - the four within-detector estimates, which are independent across detectors;
  - a class-clustered bootstrap CI, resampling whole classes with all of their
    detector rows;
  - a class-clustered permutation test, permuting the class-level pairing.

Usage:
    python scripts/32_evidence_audit.py
"""
import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from calzsad.config import load_config
from calzsad.evaluation import (COMPLIANCE_EPS)

MODELS = ['winclip', 'anomalyclip', 'adaclip', 'aaclip']
ALPHA = 0.05
AD2_MIN_NORMALS = 20      # same rule the AD 2 analysis applies


# --------------------------------------------------------------- check 1 -----

def oracle_gap_by_compliance(rd, eps=COMPLIANCE_EPS):
    draw_rows, class_rows = [], []
    for m in MODELS:
        p = os.path.join(rd, 'operational_perclass_%s_caltrain.csv' % m)
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        d['compliant'] = d.fpr <= ALPHA + eps + 1e-12
        d['budget_gap'] = d.f1_budget_oracle - d.f1
        d['realized_gap'] = d.f1_realized_oracle - d.f1

        for flag, sub in d.groupby('compliant'):
            draw_rows.append(dict(
                detector=m, subset='compliant' if flag else 'non-compliant',
                n_draws=len(sub), share=100 * len(sub) / len(d),
                mean_FPR=100 * sub.fpr.mean(),
                macro_F1=100 * sub.f1.mean(),
                budget_gap=100 * sub.budget_gap.mean(),
                realized_gap=100 * sub.realized_gap.mean()))

        # per-class view: a class is compliant if its mean realized FPR clears
        # the tolerance, i.e. it is compliant in expectation over draws
        g = d.groupby('class_name').agg(
            fpr=('fpr', 'mean'), f1=('f1', 'mean'),
            bg=('budget_gap', 'mean'), rg=('realized_gap', 'mean'))
        g['compliant'] = g.fpr <= ALPHA + eps + 1e-12
        for flag, sub in g.groupby('compliant'):
            class_rows.append(dict(
                detector=m, subset='compliant' if flag else 'non-compliant',
                n_classes=len(sub), mean_FPR=100 * sub.fpr.mean(),
                macro_F1=100 * sub.f1.mean(),
                budget_gap=100 * sub.bg.mean(),
                realized_gap=100 * sub.rg.mean()))
    return pd.DataFrame(draw_rows), pd.DataFrame(class_rows)


# --------------------------------------------------------------- check 2 -----

def ad2_condition_audit(rd):
    p = os.path.join(rd, 'ad2_condition_index.json')
    if not os.path.exists(p):
        return None
    with open(p) as f:
        ix = json.load(f)
    rows = {}
    for cls, d in ix.items():
        for c, l in zip(d['conditions'], d['labels']):
            r = rows.setdefault(c, dict(n_normal=0, n_anomaly=0,
                                        n_classes=set()))
            r['n_anomaly' if l else 'n_normal'] += 1
            r['n_classes'].add(cls)
    out = [dict(condition=c, n_normal=r['n_normal'], n_anomaly=r['n_anomaly'],
                n_classes=len(r['n_classes']),
                retained=r['n_normal'] >= AD2_MIN_NORMALS)
           for c, r in rows.items()]
    return pd.DataFrame(out).sort_values('n_normal', ascending=False)


# --------------------------------------------------------------- check 3 -----

def _shift_vs_dcompliance(rd, eps=COMPLIANCE_EPS):
    rows = []
    for m in MODELS:
        pe = os.path.join(rd, 'exchangeability_%s.csv' % m)
        pc = os.path.join(rd, 'calsize_perclass_%s.csv' % m)
        if not (os.path.exists(pe) and os.path.exists(pc)):
            continue
        e = pd.read_csv(pe)
        d = pd.read_csv(pc)
        d['compliant'] = d.fpr <= ALPHA + eps + 1e-12
        g = d.groupby(['class_name', 'K']).compliant.mean().unstack()
        if 20 not in g.columns or 80 not in g.columns:
            continue
        for _, r in e.iterrows():
            cn = r.class_name
            if cn not in g.index:
                continue
            rows.append(dict(detector=m, dataset=r.dataset, class_name=cn,
                             # Cluster on (dataset, lowercased class). The raw
                             # class_name is NOT a valid clustering key: the
                             # medical classes come out of the dumps as 'Brain'
                             # from WinCLIP/AA-CLIP and 'brain' from
                             # AnomalyCLIP/AdaCLIP, so keying on it splits one
                             # real class into two clusters and the bootstrap
                             # over-counts independent units. Lowercasing alone
                             # would be unsafe if a name recurred across
                             # datasets; verified it does not (0 collisions
                             # over 27 classes), and the dataset prefix makes
                             # that robust anyway.
                             cluster='%s/%s' % (r.dataset, cn.lower()),
                             exceed=100 * r.exceed_rate,
                             d_compliance=100 * (g.loc[cn, 80] - g.loc[cn, 20])))
    return pd.DataFrame(rows)


def spearman_robustness(rd, n_boot=10000, n_perm=10000, seed=0):
    df = _shift_vs_dcompliance(rd)
    if not len(df):
        return None, None, None
    rng = np.random.default_rng(seed)
    out = {}

    naive = stats.spearmanr(df.exceed, df.d_compliance)
    out['naive'] = dict(rho=float(naive.statistic), p=float(naive.pvalue),
                        n=int(len(df)),
                        note='detector x class pairs treated as independent')

    per_det = []
    for m, sub in df.groupby('detector'):
        r = stats.spearmanr(sub.exceed, sub.d_compliance)
        per_det.append(dict(detector=m, rho=float(r.statistic),
                            p=float(r.pvalue), n=int(len(sub))))
    per_det = pd.DataFrame(per_det)

    # class-clustered bootstrap: resample whole classes, keeping every detector
    # row for a sampled class, so the repeated measurement is preserved
    classes = df.cluster.unique()
    by_class = {c: df[df.cluster == c] for c in classes}
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(classes, len(classes), replace=True)
        b = pd.concat([by_class[c] for c in pick], ignore_index=True)
        if b.exceed.nunique() < 3:
            continue
        v = stats.spearmanr(b.exceed, b.d_compliance).statistic
        if np.isfinite(v):
            boots.append(v)
    boots = np.asarray(boots)
    out['cluster_bootstrap'] = dict(
        rho=float(np.median(boots)),
        ci_lo=float(np.percentile(boots, 2.5)),
        ci_hi=float(np.percentile(boots, 97.5)),
        n_boot=int(len(boots)), n_clusters=int(len(classes)),
        note='resamples classes with all their detector rows; cluster key is '
             '(dataset, lowercased class name)')

    # class-clustered permutation: shuffle which class-level compliance profile
    # is paired with which class-level shift profile
    obs = float(naive.statistic)
    x_all = np.concatenate([by_class[c].exceed.values for c in classes])
    null = []
    for _ in range(n_perm):
        perm = rng.permutation(classes)
        y = np.concatenate([by_class[c].d_compliance.values for c in perm])
        n = min(len(x_all), len(y))
        v = stats.spearmanr(x_all[:n], y[:n]).statistic
        if np.isfinite(v):
            null.append(v)
    null = np.asarray(null)
    out['cluster_permutation'] = dict(
        rho_obs=obs, p=float((np.abs(null) >= abs(obs)).mean()),
        n_perm=int(len(null)),
        note='permutes the class-level pairing; two-sided')
    return out, per_det, df


# ------------------------------------------------------------------ main -----

def main():
    ap = argparse.ArgumentParser(description='Reviewer-critical evidence audit')
    ap.add_argument('--n_boot', type=int, default=10000)
    ap.add_argument('--n_perm', type=int, default=10000)
    args = ap.parse_args()
    cfg = load_config()
    rd = cfg['results_dir']
    os.makedirs(rd, exist_ok=True)

    print('=' * 74)
    print('CHECK 1  Oracle gap split by whether the deployment respected the budget')
    print('=' * 74)
    draws, classes = oracle_gap_by_compliance(rd)
    if len(draws):
        print('\n-- per deployment draw (one class x one calibration seed) --')
        print(draws.round(2).to_string(index=False))
        print('\n-- per class (compliant in expectation over draws) --')
        print(classes.round(2).to_string(index=False))
        c = draws[draws.subset == 'compliant']
        n = draws[draws.subset == 'non-compliant']
        print('\ncompliant-only vs non-compliant, per detector:')
        for m in MODELS:
            cc, nn = c[c.detector == m], n[n.detector == m]
            if not len(cc):
                continue
            print('  %-12s compliant %4.1f%% of draws | budget gap %+5.2f vs '
                  '%+5.2f | realized gap %+5.2f vs %+5.2f'
                  % (m, cc.share.iloc[0], cc.budget_gap.iloc[0],
                     nn.budget_gap.iloc[0] if len(nn) else float('nan'),
                     cc.realized_gap.iloc[0],
                     nn.realized_gap.iloc[0] if len(nn) else float('nan')))
        print('\nA gap is only interpretable on the compliant subset. On the '
              'non-compliant subset it is expected to shrink or go negative, '
              'because the method is spending more budget than the oracle is '
              'allowed to.')
        draws.to_csv(os.path.join(rd, 'oracle_gap_by_compliance_draws.csv'),
                     index=False)
        classes.to_csv(os.path.join(rd, 'oracle_gap_by_compliance_classes.csv'),
                       index=False)

    print('\n' + '=' * 74)
    print('CHECK 2  MVTec AD 2 lighting-condition audit')
    print('=' * 74)
    ad2 = ad2_condition_audit(rd)
    if ad2 is None:
        print('  ad2_condition_index.json missing — run scripts/26_make_ad2_meta.py')
    else:
        print('\ntotal encoded conditions in test_public: %d' % len(ad2))
        print(ad2.to_string(index=False))
        print('\nretention rule, fixed in advance: a condition is analysed only '
              'if it carries >= %d normal images across the whole dataset '
              '(scripts/29_ad2_shift.py: MIN_NORMALS / MIN_PAIRS).'
              % AD2_MIN_NORMALS)
        for _, r in ad2[~ad2.retained].iterrows():
            print('  excluded: %-14s %d normal images over %d of 8 classes — '
                  'below the threshold, so neither a per-condition FPR nor a '
                  'paired test can be estimated from it'
                  % (r.condition, r.n_normal, r.n_classes))
        print('  retained: %s' % ', '.join(ad2[ad2.retained].condition))
        ad2.to_csv(os.path.join(rd, 'ad2_condition_audit.csv'), index=False)

    print('\n' + '=' * 74)
    print('CHECK 3  Shift magnitude vs change in compliance: robustness')
    print('=' * 74)
    res, per_det, pairs = spearman_robustness(rd, args.n_boot, args.n_perm)
    if res is None:
        print('  inputs missing')
    else:
        v = res['naive']
        print('\nnaive (what was quoted):     rho=%+.3f  p=%.2e  n=%d pairs'
              % (v['rho'], v['p'], v['n']))
        print('  -> anti-conservative: the same classes are measured by all '
              'four detectors, so the pairs are not independent.')
        print('\nwithin-detector estimates (independent across detectors):')
        print(per_det.round(4).to_string(index=False))
        cnt = pairs.groupby('cluster').size()
        print('\nclustering: %d observations over %d class clusters '
              '(rows per cluster: min %d, max %d) — key is '
              '(dataset, lowercased class name)'
              % (len(pairs), pairs.cluster.nunique(), cnt.min(), cnt.max()))
        cb = res['cluster_bootstrap']
        print('class-clustered bootstrap:   rho=%+.3f  95%% CI [%+.3f, %+.3f]'
              '  (%d resamples over %d classes)'
              % (cb['rho'], cb['ci_lo'], cb['ci_hi'], cb['n_boot'],
                 cb['n_clusters']))
        cp = res['cluster_permutation']
        print('class-clustered permutation: rho=%+.3f  p=%.4f  (%d perms)'
              % (cp['rho_obs'], cp['p'], cp['n_perm']))
        excl = 'excludes 0' if cb['ci_lo'] * cb['ci_hi'] > 0 else 'INCLUDES 0'
        print('\nverdict: the clustered 95%% CI %s. Report the clustered '
              'interval and the within-detector estimates; do not rely on the '
              'naive p-value.' % excl)
        with open(os.path.join(rd, 'spearman_robustness.json'), 'w') as f:
            json.dump(res, f, indent=2)
        per_det.to_csv(os.path.join(rd, 'spearman_by_detector.csv'), index=False)
        pairs.to_csv(os.path.join(rd, 'shift_vs_dcompliance_pairs.csv'),
                     index=False)

    print('\nwrote oracle_gap_by_compliance_{draws,classes}.csv, '
          'ad2_condition_audit.csv, spearman_robustness.json, '
          'spearman_by_detector.csv, shift_vs_dcompliance_pairs.csv')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
22_operational_report.py — Assemble the paper tables from 21_operational.py.

Emits five tables:
  T1  primary operating point per detector (macro per-class, K=20, alpha=5%)
  T2  calibration-size resolution: K -> 1/(K+1) -> realized FPR
  T3  target vs achieved FPR (feasible cells only)
  T4  per-class false-alarm distribution and compliance
  T5  v1 (pooled FPR, threshold-at-alpha oracle) vs v2 (macro, budget oracle)

Usage:
    python scripts/22_operational_report.py
"""
import os
import sys
import glob
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from calzsad.config import load_config

PRIMARY_K, PRIMARY_ALPHA, SCORE = 20, 0.05, 'top1pct'
MODELS = ['winclip', 'anomalyclip', 'adaclip', 'aaclip']
PARADIGM = {
    'winclip': 'training-free',
    'anomalyclip': 'object-agnostic prompt',
    'adaclip': 'image-adaptive hybrid prompt',
    'aaclip': 'anomaly-aware adaptation',
}
PCT = ['macro_fpr', 'worst_fpr', 'median_fpr', 'std_fpr', 'macro_abs_fpr_error',
       'macro_f1', 'macro_recall', 'macro_f1_budget_oracle',
       'macro_f1_realized_oracle', 'budget_oracle_gap', 'realized_oracle_gap',
       'pooled_fpr', 'pooled_f1', 'macro_recall_ceiling', 'compliance',
       'compliance_eps01', 'p90_fpr']


def load(kind, model, rd):
    p = os.path.join(rd, 'operational_%s_%s.csv' % (kind, model))
    return pd.read_csv(p) if os.path.exists(p) else None


def as_pct(df):
    df = df.copy()
    for c in df.columns:
        if c in PCT:
            df[c] = 100 * df[c]
    return df


def main():
    cfg = load_config()
    rd = cfg['results_dir']
    have = [m for m in MODELS if load('main', m, rd) is not None]
    if not have:
        print('no operational_main_*.csv yet — run scripts/21_operational.py')
        return

    # ---------------- T1: primary operating point ----------------
    rows = []
    for m in have:
        d = load('main', m, rd)
        p = d[(d.K == PRIMARY_K) & (d.alpha == PRIMARY_ALPHA) & (d.score == SCORE)]
        if not len(p):
            continue
        r = as_pct(p).mean(numeric_only=True)
        rows.append(dict(
            detector=m, paradigm=PARADIGM.get(m, ''), n_datasets=len(p),
            macro_fpr=r.macro_fpr, worst_fpr=r.worst_fpr,
            abs_fpr_err=r.macro_abs_fpr_error,
            compl_e02=r.compliance, compl_e01=r.compliance_eps01,
            macro_f1=r.macro_f1,
            oracle_f1=r.get('macro_f1_budget_oracle', np.nan),
            budget_gap=r.get('budget_oracle_gap', np.nan),
            realized_gap=r.get('realized_oracle_gap', np.nan),
            pooled_fpr=r.pooled_fpr, pooled_f1=r.pooled_f1))
    t1 = pd.DataFrame(rows).round(1)
    print('\n== T1  primary operating point (K=%d, alpha=%d%%, macro over classes)'
          % (PRIMARY_K, 100 * PRIMARY_ALPHA))
    print(t1.to_string(index=False))
    t1.to_csv(os.path.join(rd, 'table_T1_primary.csv'), index=False)

    # ---------------- T2: calibration-size resolution ----------------
    rows = []
    for m in have:
        d = load('main', m, rd)
        d = d[(d.score == SCORE) & (d.alpha == PRIMARY_ALPHA)]
        for K, g in d.groupby('K'):
            rows.append(dict(detector=m, K=int(K),
                             alpha_min=100 * g.alpha_min.iloc[0],
                             feasible=bool(g.feasible_rule.iloc[0]),
                             realized_fpr=100 * g.macro_fpr.mean(),
                             macro_f1=100 * g.macro_f1.mean()))
    t2 = pd.DataFrame(rows).round(2)
    print('\n== T2  calibration size vs attainable resolution (target alpha=5%)')
    print(t2.pivot_table(index='K', columns='detector',
                         values=['alpha_min', 'realized_fpr']).round(2).to_string())
    t2.to_csv(os.path.join(rd, 'table_T2_resolution.csv'), index=False)

    # ---------------- T3: target vs achieved FPR ----------------
    rows = []
    for m in have:
        d = load('main', m, rd)
        d = d[(d.score == SCORE) & (d.K == PRIMARY_K)]
        for a, g in d.groupby('alpha'):
            rows.append(dict(detector=m, target_fpr=100 * a,
                             feasible=bool(g.feasible_rule.iloc[0]),
                             achieved_fpr=100 * g.macro_fpr.mean(),
                             worst_fpr=100 * g.worst_fpr.mean(),
                             compliance=100 * g.compliance.mean(),
                             macro_f1=100 * g.macro_f1.mean()))
    t3 = pd.DataFrame(rows).round(2)
    print('\n== T3  target vs achieved FPR at K=%d  '
          '(infeasible rows must NOT be read as targeting alpha)' % PRIMARY_K)
    print(t3.to_string(index=False))
    t3.to_csv(os.path.join(rd, 'table_T3_target_fpr.csv'), index=False)

    # ---------------- T4: per-class reliability ----------------
    rows = []
    for m in have:
        d = load('perclass', m, rd)
        if d is None or not len(d):
            continue
        g = d.groupby(['dataset', 'class_name']).fpr.mean()  # mean over seeds
        rows.append(dict(detector=m, n_classes=len(g),
                         macro_fpr=100 * g.mean(), median_fpr=100 * g.median(),
                         p90_fpr=100 * g.quantile(0.9), worst_fpr=100 * g.max(),
                         viol_e02=100 * (g > PRIMARY_ALPHA + 0.02).mean(),
                         viol_e01=100 * (g > PRIMARY_ALPHA + 0.01).mean()))
    if rows:
        t4 = pd.DataFrame(rows).round(2)
        print('\n== T4  per-class false-alarm distribution (K=%d, alpha=5%%)'
              % PRIMARY_K)
        print(t4.to_string(index=False))
        t4.to_csv(os.path.join(rd, 'table_T4_perclass.csv'), index=False)

    # ---------------- T5: v1 vs v2 ----------------
    rows = []
    for m in have:
        f = os.path.join(rd, 'fewshot_%s.csv' % m)
        if not os.path.exists(f):
            continue
        v1 = pd.read_csv(f)
        v1 = v1[(v1.K == PRIMARY_K) & (v1.score == 'pixel')]
        d = load('main', m, rd)
        v2 = d[(d.K == PRIMARY_K) & (d.alpha == PRIMARY_ALPHA) & (d.score == SCORE)]
        if not len(v1) or not len(v2):
            continue
        rows.append(dict(
            detector=m,
            v1_fpr_pooled=v1.fpr.mean(), v2_fpr_macro=100 * v2.macro_fpr.mean(),
            v1_f1=v1.f1.mean(), v2_f1_macro=100 * v2.macro_f1.mean(),
            v1_oracle_gap=(v1.oracle_f1 - v1.f1).mean(),
            v2_budget_gap=100 * v2.budget_oracle_gap.mean(),
            v2_worst_fpr=100 * v2.worst_fpr.mean(),
            v2_compliance=100 * v2.compliance.mean()))
    if rows:
        t5 = pd.DataFrame(rows).round(1)
        print('\n== T5  v1 (pooled FPR, threshold-at-alpha oracle) vs '
              'v2 (macro per-class, budget-constrained oracle)')
        print(t5.to_string(index=False))
        t5.to_csv(os.path.join(rd, 'table_T5_v1_vs_v2.csv'), index=False)

    print('\nwrote table_T*.csv to', rd)


if __name__ == '__main__':
    main()

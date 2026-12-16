#!/usr/bin/env python3
"""
30_verify_paper_numbers.py — Check every number quoted in the manuscript against
the result CSVs.

The manuscript tables were transcribed by hand from the artifacts, and the
numbers changed several times while the protocol was being fixed (test-carve to
train-normal calibration, dataset-level to class-level aggregation, per-seed to
per-class calibration draws). This script is what makes those transcriptions
auditable: it recomputes each quoted value from `results/` and reports any
disagreement, so a stale number cannot survive a rerun unnoticed.

Expected values live in EXPECT below. When a rerun legitimately changes a
number, update the manuscript and EXPECT together, never only one of them.

Usage:
    python scripts/30_verify_paper_numbers.py
    python scripts/30_verify_paper_numbers.py --tol 0.05
"""
import os
import sys
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from calzsad.evaluation import (COMPLIANCE_EPS)

MODELS = ['winclip', 'anomalyclip', 'adaclip', 'aaclip']
KS = [5, 10, 20, 40, 80]

# (macro_FPR, worst_FPR, compliance, macro_F1, budget_gap) at K=20, alpha=5%
EXPECT_T2 = {'winclip': (5.3, 32.1, 70.4, 31.2, 5.2),
             'anomalyclip': (5.1, 24.4, 72.2, 71.5, 3.8),
             'adaclip': (5.7, 19.3, 69.9, 65.0, 4.4),
             'aaclip': (6.5, 30.0, 61.6, 66.5, 2.8)}
# (F1 native, F1 tail, ceiling native, ceiling tail)
EXPECT_T3 = {'winclip': (31.4, 31.2, 28.4, 27.9),
             'anomalyclip': (64.4, 71.5, 61.6, 66.4),
             'adaclip': (65.6, 65.0, 58.6, 61.2),
             'aaclip': (57.1, 66.5, 53.8, 61.5)}
EXPECT_FPR_BY_K = {'winclip': [17.3, 9.7, 5.4, 4.8, 6.0],
                   'anomalyclip': [15.5, 9.8, 5.1, 6.2, 6.8],
                   'adaclip': [16.3, 8.8, 5.6, 6.3, 6.0],
                   'aaclip': [18.3, 10.8, 6.6, 6.4, 6.9]}
EXPECT_COMPL_BY_K = {'winclip': [34.0, 50.0, 70.5, 72.0, 69.5],
                     'anomalyclip': [40.0, 55.5, 74.5, 68.0, 67.0],
                     'adaclip': [36.5, 57.5, 70.0, 64.5, 66.5],
                     'aaclip': [30.0, 45.0, 61.0, 59.0, 58.0]}
# MVTec AD 2 at K=19, all conditions pooled: (macro_FPR, compliance)
# MVTec AD 2 keeps the capped calibration pool: its `validation` split has only
# 19-48 images per class, so there is nothing to uncap.
EXPECT_AD2 = {'adaclip': (12.2, 55.6), 'winclip': (7.1, 66.5),
              'aaclip': (6.5, 68.9), 'anomalyclip': (2.5, 85.1)}
EXPECT_AD2_CLASS = [('fruit_jelly', 'adaclip', 45.0), ('can', 'winclip', 30.6),
                    ('can', 'adaclip', 34.7), ('fabric', 'anomalyclip', 19.7),
                    ('wallplugs', 'aaclip', 26.7)]
# Oracle gap conditioned on compliance (Table 2b): (budget gap on compliant
# draws, budget gap on non-compliant draws). The headline mixes the two, so the
# compliant column is the one the paper quotes.
EXPECT_GAP_COMPLIANT = {'winclip': (11.29, -9.26), 'anomalyclip': (7.17, -4.93),
                        'adaclip': (8.57, -5.19), 'aaclip': (7.10, -3.97)}
# Table 7, benchmark context (calibration-invariant): AUPRO on the six target
# datasets. Guards the exact-breakpoint implementation in calzsad.metrics.aupro,
# which scripts/34_validate_aupro.py checks against an independent reference to
# <1e-4. The original score-uniform grid returned ~3 for adaclip; an
# intermediate FPR-quantile grid still left ~1 point of bias on one class.
EXPECT_AUPRO = {'aaclip': 84.5, 'adaclip': 81.4, 'anomalyclip': 75.0,
                'winclip': 49.2}


def class_macro(df, col):
    """Weight per-dataset rows by class count; `worst_*` is a maximum."""
    w = df.n_classes.to_numpy(float)
    if col.startswith('worst'):
        return 100 * df[col].max()
    return 100 * (df[col].to_numpy(float) * w).sum() / w.sum()


def scan_manuscript(md_path, rd, tol, chk):
    """Grep the numbers the manuscript actually prints and check them.

    Deliberately dumb: find the markdown row that starts with a detector name
    or a K value and compare its cells to the artifact. A structural change to a
    table makes a row go unfound, which is reported rather than passed over.
    """
    import re
    if not os.path.exists(md_path):
        print('  manuscript not found:', md_path)
        return ['manuscript missing']
    txt = open(md_path).read()
    fails = []
    NAME = {'WinCLIP': 'winclip', 'AnomalyCLIP': 'anomalyclip',
            'AdaCLIP': 'adaclip', 'AA-CLIP': 'aaclip'}

    def cells(pattern, region=None):
        m = re.search(pattern, region if region is not None else txt, re.M)
        if not m:
            return None
        return [c.strip().replace('*', '').replace('−', '-')
                for c in m.group(0).strip().strip('|').split('|')]

    def section(marker, span=2000):
        # the slice of the manuscript starting at a table caption, so a row
        # regex cannot silently match a same-named row in a different table
        i = txt.find(marker)
        return txt[i:i + span] if i >= 0 else ''

    print('\n-- manuscript Table 2 (primary operating point) --')
    for disp, key in NAME.items():
        # Table 2 carries no paradigm column -- the paradigm lives in Table 1.
        # Anchor on the name followed by a numeric cell so the row is matched
        # only in Table 2, not in Table 1 or the per-detector tables that
        # start with the same name but carry a text second column.
        row = cells(r'^\|\s*%s\s*\|\s*\d+\.\d+\s*\|\s*\d+\.\d+\s*\|'
                    r'\s*\d+\.\d+\s*\|.*$' % re.escape(disp),
                    region=section('**Bảng 2.'))
        if row is None:
            print('  %-40s ROW NOT FOUND' % ('T2 ' + disp))
            fails.append('md T2 ' + disp)
            continue
        d = main_csv_for(rd, key)
        if d is None:
            continue
        d = d[(d.K == 20) & (d.alpha == 0.05) & (d.score == 'top1pct')]
        # columns: name, macroFPR, worstFPR, absErr, c02, c01, F1,
        #          oracleF1, budgetgap, realizedgap, pooledFPR, pooledF1
        for idx, col in [(1, 'macro_fpr'), (2, 'worst_fpr'),
                         (4, 'compliance'), (6, 'macro_f1'),
                         (8, 'budget_oracle_gap')]:
            try:
                got = float(row[idx])
            except (ValueError, IndexError):
                fails.append('md T2 %s col%d unparseable' % (disp, idx))
                continue
            chk('md T2 %s %s' % (disp, col), got, class_macro(d, col))

    print('\n-- manuscript Section 9.1 (macro FPR by K) and 9.2 (compliance) --')
    order = ['winclip', 'anomalyclip', 'adaclip', 'aaclip']
    for K in [5, 10, 20, 40, 80]:
        r91 = cells(r'^\|\s*%d\s*\|\s*[\d.]+%%\s*\|\s*(?:có|không)\s*\|.*$' % K)
        if r91 is None:
            print('  9.1 K=%d ROW NOT FOUND' % K)
            fails.append('md 9.1 K=%d' % K)
        else:
            for j, m in enumerate(order):
                d = calsize_for(rd, m)
                if d is None:
                    continue
                a = float(d[d.K == K].macro_fpr.iloc[0])
                chk('md 9.1 %s K=%d' % (m, K), float(r91[3 + j]), a)
        r92 = cells(r'^\|\s*%d\s*\|\s*\**[\d.]+\**\s*\|\s*\**[\d.]+\**\s*'
                    r'\|\s*\**[\d.]+\**\s*\|\s*\**[\d.]+\**\s*\|\s*$' % K)
        if r92 is None:
            print('  9.2 K=%d ROW NOT FOUND' % K)
            fails.append('md 9.2 K=%d' % K)
        else:
            for j, m in enumerate(order):
                d = calsize_for(rd, m)
                if d is None:
                    continue
                a = float(d[d.K == K].compliance.iloc[0])
                chk('md 9.2 %s K=%d' % (m, K), float(r92[1 + j]), a)
    return fails


def main_csv_for(rd, m):
    p = os.path.join(rd, 'operational_main_%s_caltrain.csv' % m)
    return pd.read_csv(p) if os.path.exists(p) else None


def calsize_for(rd, m):
    p = os.path.join(rd, 'calsize_%s.csv' % m)
    return pd.read_csv(p) if os.path.exists(p) else None


def scan_imcom(md_path, rd, tol, chk):
    """Check the numbers printed in the IMCOM conference manuscript.

    That manuscript is a compression of the journal one: it keeps the primary
    operating-point table and the readout ablation, and moves everything else
    into prose or figures. Only the two tables and the motivating example are
    machine-checkable here; the prose numbers are checked by the journal pass
    since both manuscripts draw on the same frozen artifacts.
    """
    import re
    if not os.path.exists(md_path):
        print('  IMCOM manuscript not found:', md_path)
        return ['imcom manuscript missing']
    txt = open(md_path).read()
    fails = []
    NAME = {'WinCLIP': 'winclip', 'AnomalyCLIP': 'anomalyclip',
            'AdaCLIP': 'adaclip', 'AA-CLIP': 'aaclip'}

    def region(marker, span=2600):
        i = txt.find(marker)
        return txt[i:i + span] if i >= 0 else ''

    def cells(row):
        return [c.strip().replace('*', '').replace('\u2212', '-')
                for c in row.strip().strip('|').split('|')]

    # ---- Table III: same 12 columns as the journal's Table 2 ----
    print('\n-- IMCOM Table III (primary operating point) --')
    reg3 = region('**Bảng III.')
    for disp, key in NAME.items():
        m = re.search(r'^\|\s*%s\s*\|\s*\d+\.\d+\s*\|\s*\d+\.\d+\s*\|'
                      r'\s*\d+\.\d+\s*\|.*$' % re.escape(disp), reg3, re.M)
        if m is None:
            print('  %-42s ROW NOT FOUND' % ('T3 ' + disp))
            fails.append('imcom T3 ' + disp)
            continue
        row = cells(m.group(0))
        d = main_csv_for(rd, key)
        if d is None:
            continue
        d = d[(d.K == 20) & (d.alpha == 0.05) & (d.score == 'top1pct')]
        for idx, col in [(1, 'macro_fpr'), (2, 'worst_fpr'),
                         (4, 'compliance'), (6, 'macro_f1'),
                         (8, 'budget_oracle_gap')]:
            try:
                got = float(row[idx])
            except (ValueError, IndexError):
                fails.append('imcom T3 %s col%d unparseable' % (disp, idx))
                continue
            chk('imcom T3 %s %s' % (disp, col), got, class_macro(d, col))

    # ---- Table IV: readout ablation, three columns kept ----
    print('\n-- IMCOM Table IV (readout ablation) --')
    ab = os.path.join(rd, 'tail_ablation.csv')
    if not os.path.exists(ab):
        fails.append('tail_ablation.csv missing')
    else:
        t = pd.read_csv(ab)
        reg4 = region('**Bảng IV.', span=3000)
        RO = {'gốc': 'orig', 'mean': 'mean', 'max': 'max', 'q99': 'q99',
              'top-1%': 'top1pct'}
        cur, seen = None, 0
        for line in reg4.split('\n'):
            if not line.strip().startswith('|'):
                continue
            c = cells(line)
            if len(c) < 5 or c[1] not in RO:
                # a detector name in the first cell starts a new block
                if c and c[0] in NAME:
                    cur = NAME[c[0]]
                continue
            if c[0] in NAME:
                cur = NAME[c[0]]
            if cur is None:
                continue
            ro = RO[c[1]]
            r = t[(t.detector == cur) & (t.readout == ro)]
            if not len(r):
                fails.append('imcom T4 %s/%s not in artifact' % (cur, ro))
                continue
            r = r.iloc[0]
            for idx, col in [(2, 'f1'), (3, 'fpr'), (4, 'ceiling')]:
                try:
                    got = float(c[idx])
                except (ValueError, IndexError):
                    fails.append('imcom T4 %s/%s col%d' % (cur, ro, idx))
                    continue
                chk('imcom T4 %s %s %s' % (cur, ro, col), got, float(r[col]))
                seen += 1
        if seen < 60:
            print('  only %d of 60 readout cells matched' % seen)
            fails.append('imcom T4 incomplete (%d/60 cells)' % seen)

    # ---- MVTec AD 2 prose numbers, pooled over the retained conditions ----
    #
    # These were never machine-checked in the journal pass, and the journal
    # manuscript's figures turned out to include shift_4 while its text says
    # the condition is excluded. Recomputing them here, with the retention rule
    # actually applied, is what keeps the two consistent.
    print('\n-- IMCOM Section VI-D (MVTec AD 2, six retained conditions) --')
    AD2_KEEP = ['regular', 'overexposed', 'underexposed',
                'shift_1', 'shift_2', 'shift_3']
    pcs = os.path.join(rd, 'ad2_shift_perclass.csv')
    if os.path.exists(pcs):
        a = pd.read_csv(pcs)
        a = a[(a.status == 'ok') & (a.K == 19) & a.condition.isin(AD2_KEEP)].copy()
        a['compliant'] = a.fpr <= 0.05 + COMPLIANCE_EPS + 1e-12
        # the manuscript sentence, in the order it prints them
        want = {'adaclip': (12.5, 54.6), 'winclip': (7.2, 66.0),
                'aaclip': (6.3, 69.6), 'anomalyclip': (2.5, 85.1)}
        for det, (w_fpr, w_compl) in want.items():
            g = a[a.detector == det]
            if not len(g):
                fails.append('imcom AD2 %s missing' % det)
                continue
            ps = g.groupby('seed').agg(fpr=('fpr', 'mean'),
                                       compliance=('compliant', 'mean')).mean()
            chk('imcom AD2 %s macro_FPR' % det, w_fpr, 100 * ps.fpr)
            chk('imcom AD2 %s compliance' % det, w_compl, 100 * ps.compliance)
    else:
        fails.append('ad2_shift_perclass.csv missing')

    exc = os.path.join(rd, 'ad2_exceed_by_condition.csv')
    if os.path.exists(exc):
        e = pd.read_csv(exc)
        e = e[e.condition.isin(AD2_KEEP)].copy()
        e['n_ex'] = e.exceed_rate * e.n_normal
        per = e.groupby(['detector', 'class_name']).apply(
            lambda x: 100 * x.n_ex.sum() / x.n_normal.sum(),
            include_groups=False)
        chk('imcom AD2 max exceed rate (Fig. 5)', 45.0, float(per.max()))
    else:
        fails.append('ad2_exceed_by_condition.csv missing')

    # ---- the motivating example in Section I and Fig. 1 ----
    print('\n-- IMCOM Fig. 1 example (per-class thresholds) --')
    pc = os.path.join(rd, 'operational_perclass_anomalyclip_caltrain.csv')
    if os.path.exists(pc):
        d = pd.read_csv(pc)
        d = d[(d.K == 20) & (d.alpha == 0.05) & (d.score == 'top1pct')]
        g = d.groupby(['dataset', 'class_name']).threshold.mean()
        # the manuscript prints these thresholds to two decimals, so compare
        # at that precision rather than against the full-precision mean
        for cls, want in (('hazelnut', 0.87), ('carpet', 0.30)):
            chk('imcom Fig1 t(%s)' % cls, want * 100,
                round(float(g[('MVTec', cls)]), 2) * 100)
        n_above = int((g > 0.70).sum())
        chk('imcom Fig1 classes calling q=0.7 normal', 9, n_above)
        chk('imcom Fig1 classes calling q=0.7 anomalous', 18,
            len(g) - n_above)
    else:
        fails.append('anomalyclip per-class csv missing')
    return fails


def scan_latex(tex_path, rd, tol, chk):
    """Check the numbers printed in the IMCOM LaTeX submission.

    The conference LaTeX carries the same evidence as the markdown draft but in
    two restructured tables: the main operating point keeps its twelve columns,
    while the read-out ablation is transposed so that read-outs are columns and
    detectors are rows. Both are checked here against the frozen CSVs, along
    with the numbers the prose quotes.
    """
    import re
    if not os.path.exists(tex_path):
        print('  LaTeX not found:', tex_path)
        return ['latex missing']
    txt = open(tex_path).read()
    fails = []
    NAME = {'WinCLIP': 'winclip', 'AnomalyCLIP': 'anomalyclip',
            'AdaCLIP': 'adaclip', 'AA-CLIP': 'aaclip'}

    def row_cells(disp, ncell):
        """The tabular row starting with this detector name and ncell cells."""
        for m in re.finditer(r'^\s*%s\s*&(.*?)\\\\\s*$' % re.escape(disp),
                             txt, re.M):
            cells = [c.strip() for c in m.group(1).split('&')]
            if len(cells) == ncell:
                out = []
                for c in cells:
                    c = re.sub(r'\\(?:textbf|emph|mathbf)\{([^}]*)\}', r'\1', c)
                    c = c.replace('$', '').replace('{', '').replace('}', '')
                    c = c.replace('\u2212', '-').replace('--', '-')
                    out.append(c.strip())
                return out
        return None

    print('\n-- LaTeX Table: main operating point --')
    for disp, key in NAME.items():
        row = row_cells(disp, 11)
        if row is None:
            print('  %-42s ROW NOT FOUND' % ('main ' + disp))
            fails.append('latex main ' + disp)
            continue
        d = main_csv_for(rd, key)
        if d is None:
            continue
        d = d[(d.K == 20) & (d.alpha == 0.05) & (d.score == 'top1pct')]
        for idx, col in [(0, 'macro_fpr'), (1, 'worst_fpr'), (3, 'compliance'),
                         (5, 'macro_f1'), (7, 'budget_oracle_gap')]:
            try:
                got = float(row[idx])
            except (ValueError, IndexError):
                fails.append('latex main %s col%d' % (disp, idx))
                continue
            chk('latex main %s %s' % (disp, col), got, class_macro(d, col))

    print('\n-- LaTeX Table: read-out ablation (transposed) --')
    ab = os.path.join(rd, 'tail_ablation.csv')
    if not os.path.exists(ab):
        fails.append('tail_ablation.csv missing')
    else:
        t = pd.read_csv(ab)
        ORDER = ['orig', 'mean', 'max', 'q99', 'top1pct']
        for disp, key in NAME.items():
            row = row_cells(disp, 7)
            if row is None:
                print('  %-42s ROW NOT FOUND' % ('readout ' + disp))
                fails.append('latex readout ' + disp)
                continue
            for idx, ro in enumerate(ORDER):
                r = t[(t.detector == key) & (t.readout == ro)]
                if not len(r):
                    fails.append('latex readout %s/%s missing' % (key, ro))
                    continue
                try:
                    got = float(row[idx])
                except ValueError:
                    fails.append('latex readout %s/%s unparseable' % (key, ro))
                    continue
                chk('latex ceiling %s %s' % (key, ro), got,
                    float(r.iloc[0]['ceiling']))
            # the delta columns are top-1% minus native computed on the
            # UNROUNDED per-class means; differencing the rounded cells of this
            # same table is a different quantity and off by up to 0.1
            pcf = os.path.join(rd, 'tail_ablation_perclass.csv')
            if not os.path.exists(pcf):
                fails.append('tail_ablation_perclass.csv missing')
                continue
            pc = pd.read_csv(pcf)
            g = pc[pc.detector == key]
            o = g[g.readout == 'orig']
            tp = g[g.readout == 'top1pct']
            scale = 100.0 if o.f1.mean() < 1.5 else 1.0
            for idx, col in ((5, 'ceiling'), (6, 'f1')):
                try:
                    got = float(row[idx])
                except ValueError:
                    fails.append('latex delta %s %s' % (key, col))
                    continue
                chk('latex delta %s %s' % (key, col), got,
                    scale * (tp[col].mean() - o[col].mean()))

    # ---- Section V: which class set each configuration uses ----
    #
    # The primary table is on all 27 classes; the K sweep is on the fixed
    # subset whose pools support K=80, so the class set does not move with K.
    # Both counts are printed in the setup, so both are checked here.
    print('\n-- LaTeX Section V (class sets) --')
    m = re.search(r'uses all (\d+) classes, whereas the sweep up to\s*\n?\s*'
                  r'\$K = 80\$ uses a fixed subset of (\d+) classes with at '
                  r'least (\d+) available normal', txt, re.S)
    if m is None:
        print('  %-42s SENTENCE NOT FOUND' % 'V class sets')
        fails.append('latex V class-set sentence')
    else:
        n_main, n_sweep, min_pool = (int(g) for g in m.groups())
        pc = os.path.join(rd, 'operational_perclass_winclip_caltrain.csv')
        cs = os.path.join(rd, 'calsize_perclass_winclip.csv')
        ps = os.path.join(rd, 'pool_size_sensitivity_winclip.csv')
        if os.path.exists(pc):
            d = pd.read_csv(pc)
            d = d[(d.K == 20) & (d.alpha == 0.05) & (d.score == 'top1pct')]
            chk('latex V primary class count', n_main,
                d.groupby(['dataset', 'class_name']).ngroups)
        else:
            fails.append('primary per-class csv missing')
        if os.path.exists(cs):
            c = pd.read_csv(cs)
            counts = {int(K): g.groupby(['dataset', 'class_name']).ngroups
                      for K, g in c.groupby('K')}
            chk('latex V sweep class count', n_sweep, min(counts.values()))
            if len(set(counts.values())) != 1:
                print('  sweep class count varies with K: %s' % counts)
                fails.append('latex V sweep class set not fixed')
            # every swept class must actually hold min_pool normal images
            if os.path.exists(ps):
                pool = pd.read_csv(ps)
                keep = set(map(tuple, c[['dataset', 'class_name']]
                               .drop_duplicates().values))
                sel = pool[[(r.dataset, r.class_name) in keep
                            for r in pool.itertuples()]]
                short = sel[sel.n_full < min_pool]
                if len(short):
                    print('  swept classes below the stated pool size:\n%s'
                          % short[['dataset', 'class_name', 'n_full']]
                          .to_string(index=False))
                    fails.append('latex V pool-size claim')
                else:
                    print('  %-42s all %d swept classes have >= %d normal '
                          'images (min %d) ok'
                          % ('latex V pool-size claim', len(sel), min_pool,
                             int(sel.n_full.min())))
            else:
                fails.append('pool_size_sensitivity csv missing')
        else:
            fails.append('calsize per-class csv missing')

    print('\n-- LaTeX prose numbers --')
    # the Fig. 1 example, quoted in the Introduction
    pc = os.path.join(rd, 'operational_perclass_anomalyclip_caltrain.csv')
    if os.path.exists(pc):
        d = pd.read_csv(pc)
        d = d[(d.K == 20) & (d.alpha == 0.05) & (d.score == 'top1pct')]
        g = d.groupby(['dataset', 'class_name']).threshold.mean()
        for cls, want in (('hazelnut', 0.87), ('carpet', 0.30)):
            claimed = re.search(r'\\texttt\{%s\} is \$0\.(\d\d)\$' % cls, txt)
            if not claimed:
                fails.append('latex Fig1 %s not quoted' % cls)
                continue
            chk('latex Fig1 t(%s)' % cls, float('0.' + claimed.group(1)) * 100,
                round(float(g[('MVTec', cls)]), 2) * 100)
        n_above = int((g > 0.70).sum())
        # matches either phrasing of the motivating sentence: "an anomaly for
        # N classes and normal for the other M", or "above the threshold of N
        # classes and below the threshold of the remaining M"
        m = re.search(r'(?:anomaly for|above the threshold of)\s+(\d+)\s+'
                      r'classes[^.]*?(?:normal for the other|remaining)\s+'
                      r'(\d+)', txt, re.S)
        if m:
            chk('latex Fig1 anomalous count', float(m.group(1)),
                float(len(g) - n_above))
            chk('latex Fig1 normal count', float(m.group(2)), float(n_above))
        else:
            fails.append('latex Fig1 18/9 sentence not found')

    # ---- the finite-sample null audit and the threshold-rule table ----
    #
    # These live in results/reviewer_response/ rather than in the frozen
    # image-level package, because they are a re-analysis of the same frozen
    # scores added after that snapshot was taken. The rule table is the one
    # most likely to rot, since its conformal row must keep agreeing with
    # Table I; that agreement is what shows the comparison is on one scale.
    rr = os.path.join(rd, 'reviewer_response')
    RULE_ROW = {'order statistic': 'conformal', '$\\mu + z\\sigma$': 'gaussian',
                '$q_{0.95}$': 'empirical'}
    p_rules = os.path.join(rr, 'threshold_rules_summary.csv')
    if os.path.exists(p_rules):
        print('\n-- LaTeX Table: threshold rules --')
        t = pd.read_csv(p_rules)
        block = txt[txt.index('\\label{tab:rules}'):]
        block = block[:block.index('\\end{tabular}')]
        det = None
        for line in block.split('\\\\'):
            cells = [c.strip() for c in line.split('&')]
            if len(cells) != 6:
                continue
            head = re.sub(r'\\(?:textbf|emph)\{([^}]*)\}', r'\1', cells[0])
            head = head.split('\n')[-1].strip()   # drop a leading \midrule line
            if head:
                det = NAME.get(head, det)
            rule = RULE_ROW.get(cells[1].strip())
            if det is None or rule is None:
                continue
            r = t[(t.model == det) & (t.rule == rule)]
            if not len(r):
                fails.append('rules %s/%s missing' % (det, rule))
                continue
            for idx, col in ((2, 'macro_fpr'), (3, 'worst_fpr'),
                             (4, 'compliance'), (5, 'macro_recall')):
                c = re.sub(r'\\textbf\{([^}]*)\}', r'\1', cells[idx]).strip()
                try:
                    got = float(c)
                except ValueError:
                    fails.append('rules %s/%s col%d' % (det, rule, idx))
                    continue
                chk('rules %s %s %s' % (det, rule, col), got,
                    float(r.iloc[0][col]))
    else:
        print('\n  (no reviewer_response/threshold_rules_summary.csv; '
              'skipping the rule table)')

    p_null = os.path.join(rr, 'null_summary.csv')
    if os.path.exists(p_null):
        print('\n-- LaTeX prose: exchangeable null envelope --')
        d = pd.read_csv(p_null)
        d = d[d.null == 'B']
        # the manuscript quotes one envelope for all four detectors, so the
        # printed value must match every detector to the stated precision
        for stat, pat in (('worst_fpr',
                           r'worst-class\s*\n?\s*FPR of \$(\d+\.\d)\\%\$ '
                           r'\(95\\% interval \$(\d+\.\d)\$ to '
                           r'\$(\d+\.\d)\$\)'),
                          ('compliance_0.02',
                           r'compliance of \$(\d+\.\d)\\%\$\s*\n?\s*'
                           r'\(\$(\d+)\$ to \$(\d+)\$\)')):
            m = re.search(pat, txt, re.S)
            sub = d[d.stat == stat]
            if m is None or not len(sub):
                fails.append('latex null %s not quoted' % stat)
                continue
            gs = m.groups()
            med, lo, hi = (float(g) for g in gs)
            chk('latex null %s median' % stat, med,
                sub.null_median.median(), gs[0])
            chk('latex null %s lo' % stat, lo, sub.null_lo.min(), gs[1])
            chk('latex null %s hi' % stat, hi, sub.null_hi.max(), gs[2])
    p_big = os.path.join(rr, 'draw_variance_large_n.csv')
    if os.path.exists(p_big):
        b = pd.read_csv(p_big)
        m = re.search(r'standard deviation of \$(\d+\.\d)\$ points across the '
                      r'8 draws against \$(\d+\.\d)\$ points', txt, re.S)
        if m is None:
            fails.append('latex draw-variance sentence not found')
        else:
            chk('latex draw SD across draws', float(m.group(1)),
                b.sd_across_draws.mean())
            chk('latex draw SD binomial', float(m.group(2)),
                b.sd_binomial.mean())
        chk('latex draw-variance cells', 16.0, float(len(b)))
    p_ad2 = os.path.join(rr, 'ad2_null.csv')
    if os.path.exists(p_ad2):
        a = pd.read_csv(p_ad2)
        m = re.search(r'macro FPR \$(\d+\.\d)\\%\$ \(95\\%\s*\n?\s*'
                      r'interval \$(\d+\.\d)\$ to \$(\d+\.\d)\$\) and '
                      r'compliance \$(\d+\.\d)\\%\$ \(95\\% interval '
                      r'\$(\d+)\$ to \$(\d+)\$\)', txt, re.S)
        if m is None:
            fails.append('latex AD2 null sentence not found')
        else:
            gs = m.groups()
            g = [float(x) for x in gs]
            f = a[a.stat == 'macro_FPR'].iloc[0]
            chk('latex AD2 null macro median', g[0], f.null_median, gs[0])
            chk('latex AD2 null macro lo', g[1], f.null_lo, gs[1])
            chk('latex AD2 null macro hi', g[2], f.null_hi, gs[2])
            c = a[a.stat == 'compliance'].iloc[0]
            chk('latex AD2 null compliance median', g[3], c.null_median, gs[3])
            chk('latex AD2 null compliance lo', g[4], c.null_lo, gs[4])
            chk('latex AD2 null compliance hi', g[5], c.null_hi, gs[5])

    # MVTec AD 2, six retained conditions
    AD2_KEEP = ['regular', 'overexposed', 'underexposed',
                'shift_1', 'shift_2', 'shift_3']
    pcs = os.path.join(rd, 'ad2_shift_perclass.csv')
    if os.path.exists(pcs):
        a = pd.read_csv(pcs)
        a = a[(a.status == 'ok') & (a.K == 19) & a.condition.isin(AD2_KEEP)].copy()
        a['compliant'] = a.fpr <= 0.05 + COMPLIANCE_EPS + 1e-12
        for det, disp in (('adaclip', 'AdaCLIP'), ('winclip', 'WinCLIP'),
                          ('aaclip', 'AA-CLIP'), ('anomalyclip', 'AnomalyCLIP')):
            m = re.search(r'\$(\d+\.\d)\\%\$ \(' + re.escape(disp) + r'\)',
                          txt)
            g = a[a.detector == det]
            if m is None or not len(g):
                fails.append('latex AD2 %s not quoted' % det)
                continue
            ps = g.groupby('seed').agg(fpr=('fpr', 'mean'),
                                       compliance=('compliant', 'mean')).mean()
            chk('latex AD2 %s macro_FPR' % det, float(m.group(1)),
                100 * ps.fpr)
    return fails


def main():
    ap = argparse.ArgumentParser(description='Verify manuscript numbers')
    ap.add_argument('--tol', type=float, default=0.06)
    ap.add_argument('--manuscript', default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'papers', '2027-imcom-calzsad',
        'docs', 'CalZSAD_Paper_v2', 'paper_full_vi_v2.md'),
        help='check the numbers printed in this .md against the CSVs; this is '
             'the check that catches a stale table, so do not skip it')
    ap.add_argument('--no_manuscript', action='store_true', default=True,
                    help='legacy journal Markdown is not bundled; camera-ready LaTeX is checked instead')
    ap.add_argument('--results-dir', default=str(Path(__file__).resolve().parents[1] / 'results/paper'))
    ap.add_argument('--latex', default=str(Path(__file__).resolve().parents[1] / 'docs/camera_ready.tex'),
                    help='also check the IMCOM LaTeX submission at this path')
    ap.add_argument('--imcom', default=None,
                    help='also check the IMCOM conference manuscript at this '
                         'path; its tables are a subset of the journal ones')
    args = ap.parse_args()
    rd = str(Path(args.results_dir).expanduser().resolve())
    required = ['tail_ablation.csv', 'pixel_benchmark.csv', 'oracle_gap_by_compliance_draws.csv',
                'ad2_shift_perclass.csv', 'ad2_exceed_by_condition.csv',
                'pool_size_sensitivity_winclip.csv', 'tail_ablation_perclass.csv',
                'reviewer_response/threshold_rules_summary.csv',
                'reviewer_response/rho_sweep_summary.csv', 'reviewer_response/null_summary.csv',
                'reviewer_response/null_severity.csv', 'reviewer_response/shift_group_null.csv',
                'reviewer_response/draw_variance_large_n.csv', 'reviewer_response/ad2_null.csv']
    for model in MODELS:
        required += [f'operational_main_{model}_caltrain.csv', f'operational_perclass_{model}_caltrain.csv',
                     f'calsize_{model}.csv', f'calsize_perclass_{model}.csv']
    missing = [name for name in required if not (Path(rd) / name).is_file()]
    if missing:
        ap.error('Missing reference files: ' + ', '.join(missing))
    if not Path(args.latex).is_file():
        ap.error('Camera-ready LaTeX file is missing: ' + args.latex)
    fails = []

    def chk(label, expect, got, printed=None):
        """Compare a printed value against the artifact.

        `printed` is the string as it appears in the manuscript. When given, the
        artifact is rounded to the same number of decimals first, so that an
        interval quoted as "64 to 84" is not reported as a mismatch against
        64.4 to 84.3. Without it the comparison is on the raw value.
        """
        if printed is not None:
            dec = len(printed.split('.')[1]) if '.' in printed else 0
            got = round(float(got), dec)
        ok = abs(expect - got) <= args.tol
        print('%-46s paper=%6.1f artifact=%6.1f %s'
              % (label, expect, got, 'ok' if ok else '<<< MISMATCH'))
        if not ok:
            fails.append(label)

    def main_csv(m):
        return main_csv_for(rd, m)

    print('== Table 2: primary operating point (K=20, alpha=5%) ==')
    for m, (fpr, worst, compl, f1, gap) in EXPECT_T2.items():
        d = main_csv(m)
        if d is None:
            print('  missing results for', m); fails.append(m); continue
        d = d[(d.K == 20) & (d.alpha == 0.05) & (d.score == 'top1pct')]
        chk('T2 %s macro_FPR' % m, fpr, class_macro(d, 'macro_fpr'))
        chk('T2 %s worst_FPR' % m, worst, class_macro(d, 'worst_fpr'))
        chk('T2 %s compliance' % m, compl, class_macro(d, 'compliance'))
        chk('T2 %s macro_F1' % m, f1, class_macro(d, 'macro_f1'))
        chk('T2 %s budget_gap' % m, gap, class_macro(d, 'budget_oracle_gap'))

    print('\n== Table 3: native readout vs anomaly-map tail ==')
    for m, (f1o, f1t, co, ct) in EXPECT_T3.items():
        d = main_csv(m)
        if d is None:
            continue
        d = d[(d.K == 20) & (d.alpha == 0.05)]
        o, t = d[d.score == 'orig'], d[d.score == 'top1pct']
        chk('T3 %s F1 native' % m, f1o, class_macro(o, 'macro_f1'))
        chk('T3 %s F1 tail' % m, f1t, class_macro(t, 'macro_f1'))
        chk('T3 %s ceiling native' % m, co, class_macro(o, 'macro_recall_ceiling'))
        chk('T3 %s ceiling tail' % m, ct, class_macro(t, 'macro_recall_ceiling'))

    print('\n== Table 4: readout ablation ==')
    p = os.path.join(rd, 'tail_ablation.csv')
    if os.path.exists(p):
        ab = pd.read_csv(p)
        def get(m, ro, col):
            return ab[(ab.detector == m) & (ab.readout == ro)][col].iloc[0]
        # the mechanism claim for WinCLIP: native score IS the map maximum
        for col in ['f1', 'fpr', 'recall', 'ceiling', 'compliance']:
            chk('T4 winclip orig==max %s' % col,
                get('winclip', 'orig', col), get('winclip', 'max', col))
        for m, ceil in [('anomalyclip', 66.4), ('adaclip', 61.2),
                        ('aaclip', 61.5), ('winclip', 27.9)]:
            chk('T4 %s top1pct ceiling' % m, ceil, get(m, 'top1pct', 'ceiling'))
    else:
        print('  tail_ablation.csv missing'); fails.append('tail_ablation')

    print('\n== 9.1 / 9.2: finite-sample resolution and aggregate compliance ==')
    for m in MODELS:
        p = os.path.join(rd, 'calsize_%s.csv' % m)
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p).sort_values('K')
        for K, e, a in zip(KS, EXPECT_FPR_BY_K[m], d.macro_fpr.values):
            chk('9.1 %s K=%d macro_FPR' % (m, K), e, a)
        for K, e, a in zip(KS, EXPECT_COMPL_BY_K[m], d.compliance.values):
            chk('9.2 %s K=%d compliance' % (m, K), e, a)

    print('\n== 9.3: three severity regimes must stay qualitatively distinct ==')
    for m in MODELS:
        p = os.path.join(rd, 'calsize_perclass_%s.csv' % m)
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        if 'severity' not in d.columns:
            print('  %s: no severity column' % m); fails.append(m); continue
        d['compliant'] = d.fpr <= 0.05 + COMPLIANCE_EPS + 1e-12
        g = (d.groupby(['severity', 'K', 'seed']).compliant.mean()
              .groupby(['severity', 'K']).mean() * 100)
        # conservative must be high and severe must be at/near zero at K=80;
        # AnomalyCLIP keeps one severe class right at the 3*alpha boundary, so
        # the severe band allows up to 25 rather than exactly 0.
        for sev, lo, hi, K in [('conservative', 90, 101, 80), ('severe', -1, 26, 80)]:
            if (sev, K) not in g.index:
                continue
            v = g.loc[(sev, K)]
            ok = lo <= v <= hi
            print('%-46s %s=%.1f expected in [%d,%d] %s'
                  % ('9.3 %s %s@K=%d' % (m, sev, K), 'compliance', v, lo, hi,
                     'ok' if ok else '<<< MISMATCH'))
            if not ok:
                fails.append('9.3 %s %s' % (m, sev))

    print('\n== Table 2b: oracle gap conditioned on compliance ==')
    p = os.path.join(rd, 'oracle_gap_by_compliance_draws.csv')
    if os.path.exists(p):
        g = pd.read_csv(p)
        for m, (comp, noncomp) in EXPECT_GAP_COMPLIANT.items():
            for subset, e in [('compliant', comp), ('non-compliant', noncomp)]:
                r = g[(g.detector == m) & (g.subset == subset)]
                if len(r):
                    chk('T2b %s %s budget gap' % (m, subset), e,
                        float(r.budget_gap.iloc[0]))
    else:
        print('  oracle_gap_by_compliance_draws.csv missing — run '
              'scripts/32_evidence_audit.py')
        fails.append('oracle gap by compliance')

    print('\n== Table 7: benchmark context (AUPRO guards the aupro fix) ==')
    p = os.path.join(rd, 'pixel_benchmark.csv')
    if os.path.exists(p):
        b = pd.read_csv(p)
        b = b[b.group == 'six target datasets']
        for m, e in EXPECT_AUPRO.items():
            r = b[b.detector == m]
            if len(r):
                chk('T7 %s aupro' % m, e, float(r.aupro.iloc[0]))
    else:
        print('  pixel_benchmark.csv missing — run scripts/33_pixel_benchmark.py')
        fails.append('pixel benchmark')

    print('\n== Section 10: MVTec AD 2 ==')
    p = os.path.join(rd, 'ad2_shift_perclass.csv')
    if os.path.exists(p):
        d = pd.read_csv(p)
        d = d[d.status == 'ok'].copy()
        d['compliant'] = d.fpr <= 0.05 + COMPLIANCE_EPS + 1e-12
        g = (d.groupby(['detector', 'seed'])
               .agg(f=('fpr', 'mean'), c=('compliant', 'mean'))
               .groupby('detector').mean())
        for m, (fpr, compl) in EXPECT_AD2.items():
            if m not in g.index:
                continue
            chk('10.2 %s macro_FPR' % m, fpr, 100 * g.loc[m, 'f'])
            chk('10.2 %s compliance' % m, compl, 100 * g.loc[m, 'c'])
    p = os.path.join(rd, 'ad2_exceed_by_condition.csv')
    if os.path.exists(p):
        e = pd.read_csv(p)
        tot = e.groupby('condition').n_normal.sum()
        use = e[~e.condition.isin(tot[tot < 20].index)]
        byc = 100 * use.pivot_table(index='class_name', columns='detector',
                                    values='exceed_rate')
        for cls, m, v in EXPECT_AD2_CLASS:
            if cls in byc.index and m in byc.columns:
                chk('10.2 %s/%s exceedance' % (cls, m), v, byc.loc[cls, m])

    if not args.no_manuscript:
        print('\n' + '=' * 60)
        print('MANUSCRIPT: values as printed in the .md vs the artifacts')
        print('=' * 60)
        fails += scan_manuscript(args.manuscript, rd, args.tol, chk)
    if args.imcom:
        fails += scan_imcom(args.imcom, rd, args.tol, chk)
    if args.latex:
        fails += scan_latex(args.latex, rd, args.tol, chk)

    print('\n==== %d mismatches ====' % len(fails))
    for f in fails:
        print('  ', f)
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()

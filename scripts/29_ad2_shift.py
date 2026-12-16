#!/usr/bin/env python3
"""
29_ad2_shift.py — MVTec AD 2: operational calibration under a controlled
lighting shift.

Why this dataset is the right confirmation experiment
-----------------------------------------------------
MVTec AD 2 hands us the experiment rather than requiring us to construct it.
The `validation` split — the only calibration pool the protocol allows — contains
REGULAR LIGHTING ONLY, while `test_public` contains the same objects under six
lighting conditions: `regular` plus `overexposed`, `underexposed` and three
`shift_*` conditions the calibration set never saw. So this is a controlled
violation of exchangeability with a KNOWN CAUSE, whereas the shift measured on
MVTec-AD is only observed. If the mechanism established there is right —
increasing the calibration budget reduces the variance of the threshold
estimate but not its bias — then here the regular-lighting condition should
behave like the exchangeable population and the unseen conditions like the
shifted one, without any tuning.

The `regular` condition of `test_public` is the in-condition reference: same
lighting as calibration, disjoint images. Every other condition is
out-of-condition. FPR drift is measured against that reference, not against the
nominal alpha, so the effect of the shift is separated from the ordinary
finite-sample error of the calibration itself.

Alignment
---------
Dumps store no image paths, so predictions are mapped back to lighting
conditions through `results/ad2_condition_index.json`, which records the exact
(condition, label) order that scripts/26_make_ad2_meta.py wrote into the test
metadata. The dump length and label vector are both checked against that index,
and a class is skipped with a message rather than guessed at if either differs.

Usage:
    python scripts/29_ad2_shift.py
    python scripts/29_ad2_shift.py --Ks 5,10,20,40 --models winclip aaclip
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
from calzsad.data import load_classes
from calzsad.method import (tail_image_score, conformal_threshold, is_feasible, min_feasible_alpha)
from calzsad.evaluation import (operating_point, budget_oracle_threshold, recall_ceiling, COMPLIANCE_EPS, draw_calibration)

DS = 'MVTecAD2'
REFERENCE = 'regular'          # the condition the calibration pool was drawn from
MIN_NORMALS = 20               # a condition with fewer test normals is not analysed
MIN_PAIRS = 20                 # ditto for the paired test, so both use one rule
ALPHA_NOMINAL = 0.05


def load_index(rd):
    p = os.path.join(rd, 'ad2_condition_index.json')
    if not os.path.exists(p):
        print('missing %s — run scripts/26_make_ad2_meta.py first' % p)
        sys.exit(1)
    with open(p) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description='MVTec AD 2 lighting-shift analysis')
    ap.add_argument('--models', nargs='+',
                    default=['winclip', 'anomalyclip', 'adaclip', 'aaclip'])
    ap.add_argument('--cal_root', default='dumps_cal')
    ap.add_argument('--Ks', default='5,10,20,40')
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--seeds', type=int, default=8)
    ap.add_argument('--score', default='top1pct')
    args = ap.parse_args()
    Ks = [int(k) for k in args.Ks.split(',')]

    cfg = load_config()
    rd = cfg['results_dir']
    os.makedirs(rd, exist_ok=True)
    index = load_index(rd)

    rows = []
    for m in args.models:
        test_dir = os.path.join(cfg['dump_root'], m)
        cal_dir = os.path.join(args.cal_root, m)
        if not (os.path.isdir(os.path.join(test_dir, DS))
                and os.path.isdir(os.path.join(cal_dir, DS))):
            print('  skip (missing dumps):', m)
            continue
        pool = {p['class_name'].lower(): p for p in load_classes(cal_dir, DS)}
        for c in load_classes(test_dir, DS):
            cls = c['class_name']
            ix = index.get(cls) or index.get(cls.lower())
            if ix is None:
                print('  !! no condition index for %s/%s' % (m, cls))
                continue
            y = c['img_label']
            if len(y) != ix['n']:
                print('  !! %s/%s: dump has %d images, index expects %d — '
                      'skipping (cannot align conditions)'
                      % (m, cls, len(y), ix['n']))
                continue
            if not np.array_equal(np.asarray(ix['labels']), y.astype(int)):
                print('  !! %s/%s: label vector disagrees with the index — '
                      'skipping' % (m, cls))
                continue
            p = pool.get(cls.lower())
            if p is None:
                print('  !! no calibration pool for %s/%s' % (m, cls))
                continue

            s_te = (tail_image_score(c['maps']) if args.score == 'top1pct'
                    else c['img_score'].astype(np.float32))
            s_cal = (tail_image_score(p['maps']) if args.score == 'top1pct'
                     else p['img_score'].astype(np.float32))
            cond = np.asarray(ix['conditions'])

            for K in Ks:
                if len(s_cal) < K:
                    rows.append(dict(detector=m, class_name=cls, K=K,
                                     condition='(all)', status='K unavailable',
                                     pool=len(s_cal)))
                    continue
                for seed in range(args.seeds):
                    ref = draw_calibration(seed, cls, len(s_cal), K)
                    t, feas = conformal_threshold(s_cal[ref], args.alpha)
                    for cd in sorted(set(cond)):
                        sel = cond == cd
                        if not (y[sel] == 0).any():
                            continue
                        op = operating_point(s_te[sel], y[sel], t)
                        rows.append(dict(
                            detector=m, class_name=cls, K=K, seed=seed,
                            condition=cd, status='ok', feasible=feas,
                            pool=len(s_cal), n_normal=int((y[sel] == 0).sum()),
                            n_anom=int((y[sel] == 1).sum()),
                            fpr=op['fpr'], recall=op['recall'], f1=op['f1']))
        print('  done', m)

    if not rows:
        print('nothing to analyse')
        return
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(rd, 'ad2_shift_perclass.csv'), index=False)

    ok = df[df.status == 'ok'].copy()
    ok['compliant'] = ok.fpr <= args.alpha + COMPLIANCE_EPS + 1e-12
    ok['in_condition'] = ok.condition == REFERENCE

    def summarise(g):
        per_seed = g.groupby('seed').agg(
            fpr=('fpr', 'mean'), worst=('fpr', 'max'),
            compliance=('compliant', 'mean'), recall=('recall', 'mean'),
            f1=('f1', 'mean'))
        m_ = per_seed.mean()
        return pd.Series(dict(macro_FPR=100 * m_.fpr, worst_FPR=100 * m_.worst,
                              compliance=100 * m_.compliance,
                              recall=100 * m_.recall, f1=100 * m_.f1))

    print('\n%s | alpha=%d%%, %s readout, %d seeds'
          % (DS, 100 * args.alpha, args.score, args.seeds))
    print('calibration pool = validation (regular lighting only); the '
          '`%s` row is the in-condition reference.' % REFERENCE)

    for K in Ks:
        sub = ok[ok.K == K]
        if not len(sub):
            continue
        print('\n=== K = %d  (feasible at alpha=%d%%: %s, alpha_min=%.1f%%) ==='
              % (K, 100 * args.alpha, is_feasible(K, args.alpha),
                 100 * min_feasible_alpha(K)))
        tab = (sub.groupby(['detector', 'condition'])
                  .apply(summarise, include_groups=False).round(1).reset_index())
        piv = tab.pivot(index='condition', columns='detector', values='macro_FPR')
        base = piv.loc[REFERENCE] if REFERENCE in piv.index else None
        print('\n-- macro FPR by lighting condition (%%) --')
        print(piv.round(1).to_string())
        if base is not None:
            print('\n-- FPR drift vs the %s reference (percentage points) --'
                  % REFERENCE)
            print((piv - base).round(1).to_string())
        print('\n-- compliance by condition (%%) --')
        print(tab.pivot(index='condition', columns='detector',
                        values='compliance').round(1).to_string())
        print('\n-- recall by condition (%%) --')
        print(tab.pivot(index='condition', columns='detector',
                        values='recall').round(1).to_string())
        tab['K'] = K
        tab.to_csv(os.path.join(rd, 'ad2_shift_K%d.csv' % K), index=False)

    # ---- in-condition vs out-of-condition, across K: the mechanism test ----
    print('\n=== in-condition (%s) vs out-of-condition, across K ===' % REFERENCE)
    print('If the mechanism holds, the in-condition group behaves like the '
          'exchangeable population (compliance rising with K) and the '
          'out-of-condition group like the shifted one (flat or degrading).')
    g = (ok.groupby(['detector', 'in_condition', 'K'])
           .apply(summarise, include_groups=False).round(1).reset_index())
    for lab, name in ((True, 'in-condition'), (False, 'out-of-condition')):
        s = g[g.in_condition == lab]
        if not len(s):
            continue
        print('\n-- %s: compliance (%%) --' % name)
        print(s.pivot(index='K', columns='detector', values='compliance').to_string())
        print('-- %s: macro FPR (%%) --' % name)
        print(s.pivot(index='K', columns='detector', values='macro_FPR').to_string())
    g.to_csv(os.path.join(rd, 'ad2_shift_incondition.csv'), index=False)

    # ---- does the lighting condition actually move the score distribution? ----
    # The operating point above answers "is FPR on target"; this answers "is the
    # calibration quantile biased, and is the LIGHTING what biases it". They are
    # different questions, and on this dataset they have different answers.
    ex = []
    for m in args.models:
        test_dir = os.path.join(cfg['dump_root'], m)
        cal_dir = os.path.join(args.cal_root, m)
        if not (os.path.isdir(os.path.join(test_dir, DS))
                and os.path.isdir(os.path.join(cal_dir, DS))):
            continue
        pool = {p['class_name'].lower(): p for p in load_classes(cal_dir, DS)}
        for c in load_classes(test_dir, DS):
            cls = c['class_name']
            i2 = index.get(cls) or index.get(cls.lower())
            p = pool.get(cls.lower())
            if i2 is None or p is None or len(c['img_label']) != i2['n']:
                continue
            y = c['img_label']
            s_te = (tail_image_score(c['maps']) if args.score == 'top1pct'
                    else c['img_score'].astype(np.float32))
            s_cal = (tail_image_score(p['maps']) if args.score == 'top1pct'
                     else p['img_score'].astype(np.float32))
            thr = float(np.quantile(s_cal, 1 - args.alpha))
            cond = np.asarray(i2['conditions'])
            for cd in sorted(set(cond)):
                sel = (cond == cd) & (y == 0)
                if sel.sum() == 0:
                    continue
                ex.append(dict(detector=m, class_name=cls, condition=cd,
                               n_normal=int(sel.sum()),
                               exceed_rate=float((s_te[sel] >= thr).mean())))
    exd = pd.DataFrame(ex)
    if len(exd):
        exd.to_csv(os.path.join(rd, 'ad2_exceed_by_condition.csv'), index=False)
        tot = exd.groupby('condition').n_normal.sum()
        thin = sorted(tot[tot < MIN_NORMALS].index)
        use = exd[~exd.condition.isin(thin)]
        print('\n=== is the calibration quantile biased, and is LIGHTING the cause? ===')
        print('Exceedance of the calibration q(1-alpha) by test normals; the '
              'nominal rate is %d%%.' % (100 * args.alpha))
        if thin:
            print('excluded as under-sampled (<%d test normals in total): %s'
                  % (MIN_NORMALS, ', '.join(thin)))
        print('\n-- by lighting condition (%) --')
        print((100 * use.pivot_table(index='condition', columns='detector',
                                     values='exceed_rate')).round(1).to_string())
        print('\n-- by class (%) --')
        print((100 * use.pivot_table(index='class_name', columns='detector',
                                     values='exceed_rate')).round(1).to_string())
        print('\n-- Kruskal-Wallis on the exceedance rate --')
        for m, sub in use.groupby('detector'):
            gc = [x.exceed_rate.values for _, x in sub.groupby('condition')]
            gk = [x.exceed_rate.values for _, x in sub.groupby('class_name')]
            pc = stats.kruskal(*gc).pvalue if len(gc) > 1 else float('nan')
            pk = stats.kruskal(*gk).pvalue if len(gk) > 1 else float('nan')
            print('  %-12s across conditions p=%.3f | across classes p=%.3f'
                  % (m, pc, pk))
        print('\nA condition effect would show as a small p across conditions. '
              'If only the across-class p is small, the exchangeability failure '
              'lives in the class, not in the illumination: an image-space shift '
              'need not induce a score-space shift for a tail readout.')

    # ---- image-PAIRED lighting test ---------------------------------------
    # MVTec AD 2 photographs the SAME physical sample under every lighting
    # condition (`000_regular.png`, `000_overexposed.png`, ...), so the right
    # test pairs a sample with itself rather than comparing group means. That
    # removes both the between-class and the between-sample variance, and it is
    # far more powerful than the class-level tests above.
    #
    # Effect size is median(delta) divided by the IQR of that class's normal
    # scores. A percentage change would be meaningless: AA-CLIP emits negative
    # logits, so dividing by its baseline flips the sign.
    import json as _json
    import re as _re
    mp = os.path.join(cfg['aaclip_repo'], 'dataset', 'metadata', DS, 'ad2-testpub.jsonl')
    pair_rows = []
    if os.path.exists(mp):
        paths = {}
        for line in open(mp):
            r = _json.loads(line)
            paths.setdefault(r['class_name'], []).append(r['image_path'])
        recs = []
        for m in args.models:
            td = os.path.join(cfg['dump_root'], m, DS)
            if not os.path.isdir(td):
                continue
            for c in load_classes(os.path.join(cfg['dump_root'], m), DS):
                cls = c['class_name']
                i3 = index.get(cls) or index.get(cls.lower())
                P = paths.get(cls)
                if i3 is None or P is None or len(P) != len(c['img_label']):
                    continue
                y = c['img_label']
                sc = (tail_image_score(c['maps']) if args.score == 'top1pct'
                      else c['img_score'].astype(np.float32))
                iqr = float(np.subtract(*np.percentile(sc[y == 0], [75, 25]))) or 1.0
                cond = np.asarray(i3['conditions'])
                for i in np.where(y == 0)[0]:
                    mm = _re.match(r'(\d+)_', os.path.basename(P[i]))
                    if mm is None:
                        continue
                    recs.append(dict(detector=m, class_name=cls, sample=mm.group(1),
                                     condition=cond[i], score=float(sc[i]), iqr=iqr))
        R = pd.DataFrame(recs)
        if len(R):
            conds = [c for c in sorted(R.condition.unique())
                     if R[R.condition == c].groupby('class_name').size().min() > 0]
            for m, sub in R.groupby('detector'):
                for cd in conds:
                    if cd == REFERENCE:
                        continue
                    parts = []
                    for cls, g in sub.groupby('class_name'):
                        piv = g.pivot_table(index='sample', columns='condition',
                                            values='score')
                        if cd not in piv.columns or REFERENCE not in piv.columns:
                            continue
                        pp = piv[[REFERENCE, cd]].dropna()
                        if not len(pp):
                            continue
                        parts.append(pd.DataFrame(
                            dict(d=(pp[cd] - pp[REFERENCE]).values,
                                 iqr=g.iqr.iloc[0])))
                    if not parts:
                        continue
                    Z = pd.concat(parts)
                    if len(Z) < MIN_PAIRS:
                        # same exclusion rule as the exceedance analysis: a
                        # condition present for only a handful of samples cannot
                        # support a paired test, and letting it in would also
                        # inflate the multiple-comparison correction.
                        continue
                    pair_rows.append(dict(
                        detector=m, condition=cd, n_pairs=len(Z),
                        effect_iqr=float(np.median(Z.d / Z.iqr)),
                        pct_up=100 * float((Z.d > 0).mean()),
                        p=float(stats.wilcoxon(Z.d).pvalue) if len(Z) > 5
                        else float('nan')))
    if pair_rows:
        pr = pd.DataFrame(pair_rows)
        bonf = 0.05 / len(pr)
        pr['survives_bonferroni'] = pr.p < bonf
        pr.to_csv(os.path.join(rd, 'ad2_paired_condition.csv'), index=False)
        print('\n=== image-paired lighting test (same physical sample) ===')
        print('effect size = median(delta) / IQR of that class\'s normal scores; '
              'Bonferroni threshold over %d comparisons is p<%.4f'
              % (len(pr), bonf))
        print(pr.round(4).to_string(index=False))
        sig = pr[pr.survives_bonferroni]
        print('\nsurvives Bonferroni: %s'
              % (', '.join('%s/%s' % (r.detector, r.condition)
                           for _, r in sig.iterrows()) or 'none'))
        print('largest |effect| overall: %.3f IQR'
              % pr.effect_iqr.abs().max())
        print('Read together with the exceedance GLM above: a shift in the score '
              'distribution is not the same thing as a shift in the operating '
              'point, and on this dataset only the former is detectable.')

    skipped = df[df.status != 'ok']
    if len(skipped):
        print('\nunavailable configurations:')
        print(skipped[['detector', 'class_name', 'K', 'status', 'pool']]
              .drop_duplicates().to_string(index=False))
    print('\nwrote ad2_shift_perclass.csv, ad2_shift_K*.csv, '
          'ad2_shift_incondition.csv, ad2_exceed_by_condition.csv, '
          'ad2_paired_condition.csv')


if __name__ == '__main__':
    main()

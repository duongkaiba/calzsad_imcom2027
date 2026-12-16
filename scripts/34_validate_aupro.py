#!/usr/bin/env python3
"""
34_validate_aupro.py — validate calzsad.metrics.aupro against an exact-threshold
reference, independently implemented.

Why: aupro used to build its threshold grid uniformly over the score range,
which on heavy-tailed maps never samples the [0, fpr_limit] window being
integrated. AdaCLIP MPDD/connector returned 0.004 while its pixel AUROC was
0.977; after switching to an FPR-quantile grid it returns 0.903. A change that
large has to be shown to be a fix and not a second bug, so this compares four
computations of the same quantity on the same data:

  reference   exact-threshold integral, written here from the PRO definition
              without reusing anything in calzsad.metrics. FPR(t) is a step function
              of t whose breakpoints are the normal-pixel values, so evaluating
              PRO at those breakpoints and summing PRO * dFPR is exact up to the
              rank spacing used (reported, ~1e-6 in FPR).
  fixed       calzsad.metrics.aupro as it now stands (FPR-quantile grid, n_th=80).
  old_80      the previous score-uniform grid at its original n_th=80.
  old_dense   the same score-uniform grid at a very large n_th.

The last one is the decisive check. If the old grid converges to the reference
once it is dense enough, then the old implementation was correct in DEFINITION
and wrong only in SAMPLING, which is exactly the diagnosis. If instead it
converges somewhere else, the diagnosis is wrong and the fix is suspect.

Reference implementation notes: regions are 8-connectivity connected components
of each ground-truth mask, PRO is the unweighted mean over regions of the
fraction of that region above threshold, FPR is over non-mask pixels of the same
images, and the integral is normalised by fpr_limit. Overlap per region is
obtained by pre-sorting each region's scores and using searchsorted, so every
threshold is evaluated exactly rather than on a grid.

Usage:
    python scripts/34_validate_aupro.py
    python scripts/34_validate_aupro.py --cases adaclip:MPDD:connector
"""
import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from calzsad.config import load_config
from calzsad.data import load_classes
from calzsad.metrics import aupro as aupro_fixed, pixel_metrics

# the case that motivated the fix, plus one per remaining detector and a
# small-map and a large-map case so the check is not specific to one scale
DEFAULT_CASES = [
    'adaclip:MPDD:connector',       # 0.004 -> 0.903 under the fix
    'winclip:MPDD:connector',       # same class, 256x256 maps
    'aaclip:MPDD:connector',        # negative-logit scores
    'anomalyclip:MPDD:connector',
    'adaclip:BTAD:01',
    'winclip:MVTec:bottle',
    'aaclip:MVTec:grid',
]


def reference_aupro(maps, masks, fpr_limit=0.3, max_thresholds=200_000,
                    max_imgs=150, seed=0):
    """Exact-threshold PRO integral. Independent of calzsad.metrics."""
    masks = (np.asarray(masks) > 0.5)
    maps = np.asarray(maps, dtype=np.float64)
    idx = np.where(masks.reshape(len(masks), -1).any(1))[0]
    if len(idx) == 0:
        return np.nan, {}
    if len(idx) > max_imgs:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(idx, max_imgs, replace=False))
    amaps, m = maps[idx], masks[idx]

    # regions: 8-connectivity components, each contributing equally to PRO
    struct = ndimage.generate_binary_structure(2, 2)
    region_scores = []
    for a, mm in zip(amaps, m):
        lab, k = ndimage.label(mm, structure=struct)
        for r in range(1, k + 1):
            v = np.sort(a[lab == r])
            if v.size:
                region_scores.append(v)
    if not region_scores:
        return np.nan, {}

    neg = np.sort(amaps[~m])
    n_neg = neg.size
    if n_neg == 0:
        return np.nan, {}

    # FPR(t) = (#neg >= t) / n_neg, a step function whose breakpoints are the
    # negative-pixel values. Only FPR <= fpr_limit matters, i.e. the top
    # fpr_limit fraction of the negatives.
    k_max = int(np.ceil(fpr_limit * n_neg))
    ranks = np.unique(np.linspace(0, k_max, min(max_thresholds, k_max + 1))
                      .round().astype(np.int64))
    ranks = ranks[(ranks >= 0) & (ranks <= n_neg)]
    # threshold that admits exactly `r` negatives is the r-th largest negative
    ths = np.array([neg[n_neg - r] if 0 < r <= n_neg else neg[-1] + 1.0
                    for r in ranks], dtype=np.float64)

    fpr = np.array([(n_neg - np.searchsorted(neg, t, side='left')) / n_neg
                    for t in ths])
    pro = np.zeros_like(fpr)
    for v in region_scores:
        pro += (v.size - np.searchsorted(v, ths, side='left')) / v.size
    pro /= len(region_scores)

    o = np.argsort(fpr)
    fpr, pro = fpr[o], pro[o]
    keep = fpr <= fpr_limit + 1e-12
    fpr, pro = fpr[keep], pro[keep]
    if fpr.size < 2:
        return np.nan, {}
    _t = getattr(np, 'trapezoid', None) or np.trapz
    area = _t(pro, fpr)
    info = dict(n_regions=len(region_scores), n_neg=int(n_neg),
                n_thresholds=int(fpr.size), n_images=int(len(idx)),
                fpr_resolution=float(np.diff(fpr).max()) if fpr.size > 1 else np.nan,
                fpr_reached=float(fpr.max()))
    return float(area / fpr_limit), info


def old_aupro(maps, masks, n_th=80, fpr_limit=0.3, max_imgs=150, seed=0):
    """The previous implementation: threshold grid uniform over the SCORE range."""
    masks = np.asarray(masks).astype(np.uint8)
    idx = np.where(masks.reshape(len(masks), -1).sum(1) > 0)[0]
    if len(idx) == 0:
        return np.nan
    if len(idx) > max_imgs:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(idx, max_imgs, replace=False))
    amaps, m = maps[idx], masks[idx]
    inv = (1 - m).astype(bool)
    n_neg = inv.sum()
    regions = []
    for mm in m:
        lab, k = ndimage.label(mm)
        regions.append([(lab == r) for r in range(1, k + 1)])
    ths = np.linspace(amaps.min(), amaps.max(), n_th)
    pros, fprs = [], []
    for th in ths[::-1]:
        b = amaps >= th
        ov = [(bi & r).sum() / (r.sum() + 1e-8)
              for bi, regs in zip(b, regions) for r in regs]
        if not ov:
            continue
        pros.append(np.mean(ov))
        fprs.append((b & inv).sum() / (n_neg + 1e-8))
    fprs, pros = np.array(fprs), np.array(pros)
    keep = fprs <= fpr_limit
    if keep.sum() < 2:
        return np.nan
    x, y = fprs[keep], pros[keep]
    o = np.argsort(x)
    f = getattr(np, 'trapezoid', None) or np.trapz
    return float(f(y[o], x[o]) / fpr_limit)


def main():
    ap = argparse.ArgumentParser(description='Validate the AUPRO fix')
    ap.add_argument('--cases', nargs='+', default=DEFAULT_CASES,
                    help='detector:dataset:class')
    ap.add_argument('--dense', type=int, default=20000,
                    help='n_th for the old score-uniform grid, densified')
    ap.add_argument('--tol', type=float, default=0.01,
                    help='max |fixed - reference| accepted')
    args = ap.parse_args()

    cfg = load_config()
    rows, fails = [], []
    for case in args.cases:
        det, ds, cls = case.split(':')
        try:
            classes = load_classes(os.path.join(cfg['dump_root'], det), ds,
                                   epoch=cfg.get('epoch'))
        except FileNotFoundError:
            print('  skip (no dumps):', case)
            continue
        sel = [c for c in classes if c['class_name'] == cls]
        if not sel:
            print('  skip (class not found):', case)
            continue
        c = sel[0]
        t0 = time.time()
        ref, info = reference_aupro(c['maps'], c['masks'])
        t_ref = time.time() - t0
        fix = aupro_fixed(c['maps'], c['masks'])
        o80 = old_aupro(c['maps'], c['masks'], n_th=80)
        odn = old_aupro(c['maps'], c['masks'], n_th=args.dense)
        px = pixel_metrics(c['maps'], c['masks'])
        rows.append(dict(
            case=case, pixel_auroc=px['auroc'], reference=ref, fixed=fix,
            old_80=o80, old_dense=odn,
            err_fixed=abs(fix - ref), err_old80=abs(o80 - ref),
            err_old_dense=abs(odn - ref),
            n_regions=info.get('n_regions'), n_thresholds=info.get('n_thresholds'),
            fpr_res=info.get('fpr_resolution'), ref_secs=round(t_ref, 1)))
        print('  done %-32s ref=%.4f fixed=%.4f old80=%.4f old_dense=%.4f '
              '(%.0fs)' % (case, ref, fix, o80, odn, t_ref))

    if not rows:
        print('nothing validated')
        return
    d = pd.DataFrame(rows)
    rd = cfg['results_dir']
    os.makedirs(rd, exist_ok=True)
    d.to_csv(os.path.join(rd, 'aupro_validation.csv'), index=False)

    print('\n== AUPRO: exact-threshold reference vs implementations ==')
    print(d[['case', 'pixel_auroc', 'reference', 'fixed', 'old_80',
             'old_dense']].round(4).to_string(index=False))
    print('\n== absolute error against the reference ==')
    print(d[['case', 'err_fixed', 'err_old80', 'err_old_dense']]
          .round(4).to_string(index=False))
    print('\nreference resolution: %d-%d thresholds per case, max FPR step %.2e'
          % (d.n_thresholds.min(), d.n_thresholds.max(), d.fpr_res.max()))

    bad = d[d.err_fixed > args.tol]
    if len(bad):
        print('\nFIXED IMPLEMENTATION DISAGREES with the reference on:')
        print(bad[['case', 'reference', 'fixed', 'err_fixed']].round(4)
              .to_string(index=False))
        fails.append('fixed vs reference')
    else:
        print('\nfixed vs reference: max error %.4f, within tol %.3f on all %d '
              'cases.' % (d.err_fixed.max(), args.tol, len(d)))

    conv = d.err_old_dense < d.err_old80
    print('\ndiagnosis check — does the old grid converge to the reference once '
          'densified? %d/%d cases improve (mean error %.4f at n_th=80 -> %.4f '
          'at n_th=%d).'
          % (int(conv.sum()), len(d), d.err_old80.mean(),
             d.err_old_dense.mean(), args.dense))
    print('If the old grid converges to the same value, its definition was '
          'right and only its sampling was wrong, which is the stated '
          'diagnosis. The fix changes where the curve is sampled, not what is '
          'being integrated.')

    print('\nwrote aupro_validation.csv')
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()

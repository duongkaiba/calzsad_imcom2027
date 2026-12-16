"""
metrics.py — All evaluation metrics for CalZSAD paper.

Image-level:  AUROC, AP
Pixel-level:  AUROC, AP, AUPRO, AUPIMO
Calibration:  ECE
Deployment:   F1@threshold, F1_max
"""
import numpy as np
from scipy import ndimage
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

from .data import flat_subsample

EPS = 1e-8


def _trapz(y, x):
    fn = getattr(np, 'trapezoid', None)
    return fn(y, x) if fn is not None else np.trapz(y, x)


# ---------- helpers ----------

def has_both(y):
    """Check that y contains both 0 and 1."""
    u = np.unique(y)
    return (0 in u) and (1 in u)


# ---------- image-level ----------

def image_metrics(score, label):
    """Return dict(auroc, ap) for image-level scores."""
    if not has_both(label):
        return dict(auroc=np.nan, ap=np.nan)
    return dict(
        auroc=roc_auc_score(label, score),
        ap=average_precision_score(label, score),
    )


# ---------- pixel-level ----------

def pixel_metrics(maps, masks):
    """Return dict(auroc, ap) for pixel-level anomaly maps."""
    if masks.sum() == 0:
        return dict(auroc=np.nan, ap=np.nan)
    s, y = flat_subsample(maps, masks)
    if not has_both(y):
        return dict(auroc=np.nan, ap=np.nan)
    return dict(
        auroc=roc_auc_score(y, s),
        ap=average_precision_score(y, s),
    )


def aupro(maps, masks, n_th=20000, fpr_limit=0.3, max_imgs=150, seed=0):
    """Per-Region Overlap integrated over FPR in [0, fpr_limit], normalised.

    Thresholds are the achievable FPR breakpoints, i.e. the ranked values of the
    normal pixels, and each region's overlap is read off a per-region sorted
    array with searchsorted. So a threshold is never interpolated and the curve
    is evaluated where it actually steps.

    This replaces two earlier versions, both of which under-reported:

      * a grid uniform over the SCORE range. On heavy-tailed maps it never
        samples the window being integrated: AdaCLIP's maps have a median near
        2e-07 against a max near 1, so ~99% of the grid lands above the 99th
        percentile where FPR is ~0, and AUPRO collapsed to 0.004 for a class
        whose pixel AUROC is 0.977.
      * a grid uniform over FPR built from np.quantile. Better, but the
        interpolated thresholds collapse under np.unique on float16 dumps, which
        left a systematic underestimate that shrank only slowly with n_th
        (~0.010 on AdaCLIP BTAD/01 even at n_th=5000).

    scripts/34_validate_aupro.py checks this against an independently written
    exact-threshold reference; agreement is ~1e-4 or better.
    """
    masks = np.asarray(masks) > 0.5
    maps = np.asarray(maps, dtype=np.float32)
    idx = np.where(masks.reshape(len(masks), -1).any(1))[0]
    if len(idx) == 0:
        return np.nan
    if len(idx) > max_imgs:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(idx, max_imgs, replace=False))
    amaps, m = maps[idx], masks[idx]

    # every connected component counts once, whatever its area
    struct = ndimage.generate_binary_structure(2, 2)
    regions = []
    for a, mm in zip(amaps, m):
        lab, k = ndimage.label(mm, structure=struct)
        for r in range(1, k + 1):
            v = np.sort(a[lab == r])
            if v.size:
                regions.append(v)
    if not regions:
        return np.nan

    neg = np.sort(amaps[~m])
    n_neg = neg.size
    if n_neg == 0:
        return np.nan

    # admitting exactly r normal pixels means thresholding at the r-th largest
    # one, so ranks in [0, fpr_limit * n_neg] enumerate the reachable FPRs
    k_max = int(np.ceil(fpr_limit * n_neg))
    ranks = np.unique(np.linspace(0, k_max, min(n_th, k_max + 1))
                      .round().astype(np.int64))
    ranks = ranks[(ranks >= 0) & (ranks <= n_neg)]
    if ranks.size < 2:
        return np.nan
    ths = np.where(ranks > 0, neg[n_neg - np.clip(ranks, 1, n_neg)],
                   neg[-1] + 1.0).astype(np.float64)

    fpr = (n_neg - np.searchsorted(neg, ths, side='left')) / n_neg
    pro = np.zeros(ths.size, dtype=np.float64)
    for v in regions:
        pro += (v.size - np.searchsorted(v, ths, side='left')) / v.size
    pro /= len(regions)

    o = np.argsort(fpr)
    fpr, pro = fpr[o], pro[o]
    keep = fpr <= fpr_limit + 1e-12
    fpr, pro = fpr[keep], pro[keep]
    if fpr.size < 2:
        return np.nan
    return float(_trapz(pro, fpr) / fpr_limit)


def aupimo(maps, masks, img_label, fpr_lb=1e-3, fpr_ub=1e-1, n=50,
           max_imgs=300, seed=0):
    """
    Simplified AUPIMO (Bertoldo et al., 2024).
    For camera-ready, cross-check with anomalib.
    """
    normal = maps[img_label == 0]
    if len(normal) == 0:
        return np.nan
    neg = normal.reshape(-1)
    fprs = np.logspace(np.log10(fpr_lb), np.log10(fpr_ub), n)
    ths = np.quantile(neg, 1 - fprs)

    aidx = [i for i in np.where(img_label == 1)[0] if masks[i].sum() > 0]
    if not aidx:
        return np.nan
    if len(aidx) > max_imgs:
        rng = np.random.default_rng(seed)
        aidx = list(np.sort(rng.choice(aidx, max_imgs, replace=False)))

    logf = np.log10(fprs)
    span = logf[-1] - logf[0]
    vals = []
    for i in aidx:
        mb = masks[i].astype(bool)
        mp = maps[i]
        tpr = np.array([(mp[mb] >= t).mean() for t in ths])
        vals.append(_trapz(tpr, logf) / span)
    return float(np.mean(vals))


# ---------- calibration ----------

def ece(prob, label, n_bins=15):
    """Expected Calibration Error."""
    prob = np.clip(prob, 0, 1)
    label = label.astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    e, N = 0.0, len(prob)
    for i in range(n_bins):
        hi = prob <= bins[i + 1] if i == n_bins - 1 else prob < bins[i + 1]
        mb = (prob >= bins[i]) & hi
        if mb.sum() == 0:
            continue
        e += (mb.sum() / N) * abs(label[mb].mean() - prob[mb].mean())
    return float(e)


# ---------- deployment ----------

def f1_at(score, label, th):
    """F1 score at a specific threshold."""
    return f1_score(label, (score >= th).astype(int), zero_division=0)


def f1_max(score, label, n=200):
    """Best achievable F1 over a grid of thresholds (oracle)."""
    ths = np.quantile(score, np.linspace(0, 1, n))
    return float(max(f1_at(score, label, t) for t in ths))


# ---------- operating-point metrics (fixed threshold) ----------

def recall_at(score, label, th):
    pos = label == 1
    if pos.sum() == 0:
        return np.nan
    return float(((score >= th) & pos).sum() / pos.sum())


def precision_at(score, label, th):
    pred = score >= th
    if pred.sum() == 0:
        return 0.0
    return float((pred & (label == 1)).sum() / pred.sum())


def fpr_at(score, label, th):
    neg = label == 0
    if neg.sum() == 0:
        return np.nan
    return float(((score >= th) & neg).sum() / neg.sum())


def recall_at_far(score, label, far):
    """Recall at the threshold that yields exactly `far` FPR on the negatives.

    This is an oracle operating point (uses labels only to fix FPR); it measures
    the detector's separability at a deployment-relevant FPR, independent of how
    a method picks its threshold. Use it as the ceiling for method recall.
    """
    neg = score[label == 0]
    pos = score[label == 1]
    if len(neg) == 0 or len(pos) == 0:
        return np.nan
    t = np.quantile(neg, 1 - far)
    return float((pos >= t).mean())

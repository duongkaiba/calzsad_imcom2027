"""Experimental sampling, operating-point metrics and oracle diagnostics.

These utilities measure CAL-ZSAD; label-based oracles are not deployable
calibration. Compute class-level metrics before macro aggregation.
"""
import hashlib
import numpy as np

EPS = 1e-12
COMPLIANCE_EPS = 0.02


def calibration_rng(seed, class_key):
    """A generator determined only by (seed, class), not by iteration order.

    Sharing one generator across classes makes each class's calibration draw
    depend on how many classes were processed before it, so adding or removing a
    dataset silently changes every later class's draw and two analyses of the
    same run stop agreeing. Deriving the stream from a stable hash of the class
    name fixes the draw per (seed, class), which is what makes paired
    comparisons across scripts valid. `hash()` cannot be used: Python salts
    string hashing per process.
    """
    h = hashlib.blake2b(str(class_key).encode('utf-8'), digest_size=8).digest()
    return np.random.default_rng([int(seed), int.from_bytes(h, 'big')])


def draw_calibration(seed, class_key, n_pool, K):
    """K distinct calibration indices for one (seed, class)."""
    return calibration_rng(seed, class_key).choice(n_pool, K, replace=False)


def _sweep(score, label):
    """Pre-sort helper: ascending scores with suffix counts of pos/neg.

    For a threshold t, i = searchsorted(s_asc, t, 'left') gives
    tp = pos_suffix[i], fp = neg_suffix[i] for the rule s >= t.
    """
    s = np.asarray(score, dtype=float)
    y = np.asarray(label).astype(int)
    o = np.argsort(s, kind='mergesort')
    s_asc, y_asc = s[o], y[o]
    pos_suffix = np.concatenate([np.cumsum((y_asc == 1)[::-1])[::-1], [0]])
    neg_suffix = np.concatenate([np.cumsum((y_asc == 0)[::-1])[::-1], [0]])
    return s_asc, pos_suffix, neg_suffix, int((y_asc == 1).sum()), int((y_asc == 0).sum())


def _prf_from_counts(tp, fp, n_pos, n_neg):
    prec = tp / max(tp + fp, 1)
    rec = tp / max(n_pos, 1)
    f1 = 2 * prec * rec / max(prec + rec, EPS)
    fpr = fp / max(n_neg, 1)
    return f1, rec, prec, fpr


def operating_point(score, label, t):
    """Per-class operating point at threshold t under the rule s >= t."""
    s_asc, ps, ns, n_pos, n_neg = _sweep(score, label)
    i = int(np.searchsorted(s_asc, t, side='left'))
    tp, fp = int(ps[i]), int(ns[i])
    f1, rec, prec, fpr = _prf_from_counts(tp, fp, n_pos, n_neg)
    return dict(f1=f1, recall=rec, precision=prec, fpr=fpr,
                tp=tp, fp=fp, n_pos=n_pos, n_neg=n_neg, threshold=float(t))


def _candidate_thresholds(score):
    """Every threshold that yields a distinct decision set, plus 'reject none'."""
    u = np.unique(np.asarray(score, dtype=float))
    return np.concatenate([u, [u[-1] + 1.0]]) if len(u) else np.array([0.0])


def _constrained_argmax(score, label, budget, objective='f1'):
    """argmax objective over thresholds with FPR <= budget. Label-based."""
    s_asc, ps, ns, n_pos, n_neg = _sweep(score, label)
    cand = _candidate_thresholds(score)
    idx = np.searchsorted(s_asc, cand, side='left')
    tp, fp = ps[idx].astype(float), ns[idx].astype(float)
    fpr = fp / max(n_neg, 1)
    prec = tp / np.clip(tp + fp, 1, None)
    rec = tp / max(n_pos, 1)
    f1 = 2 * prec * rec / np.clip(prec + rec, EPS, None)
    obj = f1 if objective == 'f1' else rec

    ok = fpr <= budget + 1e-12
    if not ok.any():           # 'reject none' is always feasible, so unreachable
        return float(cand[-1])
    j = int(np.argmax(np.where(ok, obj, -np.inf)))
    return float(cand[j])


def budget_oracle_threshold(score, label, alpha):
    """t* = argmax_t F1(t) s.t. FPR(t) <= alpha. Primary comparator."""
    return _constrained_argmax(score, label, alpha, 'f1')


def realized_oracle_threshold(score, label, alpha_hat):
    """t* = argmax_t F1(t) s.t. FPR(t) <= realized FPR of the method."""
    return _constrained_argmax(score, label, alpha_hat, 'f1')


def recall_ceiling(score, label, alpha):
    """max recall s.t. FPR <= alpha — pure detector separability at the budget."""
    t = _constrained_argmax(score, label, alpha, 'recall')
    return operating_point(score, label, t)['recall']


def _q(a, p):
    return float(np.quantile(a, p)) if len(a) else float('nan')


def aggregate_classes(rows, alpha, eps=COMPLIANCE_EPS):
    """Macro-average a list of per-class operating points.

    `rows` items need: fpr, f1, recall, precision, tp, fp, n_pos, n_neg and
    (optionally) f1_budget_oracle / f1_realized_oracle.
    Pooled figures are kept but are SECONDARY: they may hide per-class failure.
    """
    if not rows:
        return {}
    fpr = np.array([r['fpr'] for r in rows], dtype=float)
    f1 = np.array([r['f1'] for r in rows], dtype=float)
    rec = np.array([r['recall'] for r in rows], dtype=float)
    prec = np.array([r['precision'] for r in rows], dtype=float)

    tp = sum(r['tp'] for r in rows)
    fp = sum(r['fp'] for r in rows)
    n_pos = sum(r['n_pos'] for r in rows)
    n_neg = sum(r['n_neg'] for r in rows)
    p_f1, p_rec, _, p_fpr = _prf_from_counts(tp, fp, n_pos, n_neg)

    out = dict(
        n_classes=len(rows),
        # primary: per-class false-alarm reliability
        macro_fpr=float(fpr.mean()),
        median_fpr=_q(fpr, 0.5),
        worst_fpr=float(fpr.max()),
        std_fpr=float(fpr.std(ddof=0)),
        p75_fpr=_q(fpr, 0.75),
        p90_fpr=_q(fpr, 0.90),
        macro_abs_fpr_error=float(np.abs(fpr - alpha).mean()),
        compliance=float((fpr <= alpha + eps + 1e-12).mean()),
        compliance_eps=float(eps),
        # primary: utility at the operating point
        macro_f1=float(f1.mean()),
        macro_recall=float(rec.mean()),
        macro_precision=float(prec.mean()),
        # secondary
        pooled_fpr=float(p_fpr),
        pooled_f1=float(p_f1),
        pooled_recall=float(p_rec),
    )
    for key, tag in (('f1_budget_oracle', 'budget'),
                     ('f1_realized_oracle', 'realized')):
        if key in rows[0]:
            v = np.array([r[key] for r in rows], dtype=float)
            out['macro_f1_%s_oracle' % tag] = float(v.mean())
            out['%s_oracle_gap' % tag] = float(v.mean() - f1.mean())
    if 'recall_ceiling' in rows[0]:
        v = np.array([r['recall_ceiling'] for r in rows], dtype=float)
        out['macro_recall_ceiling'] = float(v.mean())
    return out


def compliance_at(fprs, alpha, eps):
    """Fraction of classes with FPR_c <= alpha + eps."""
    f = np.asarray(fprs, dtype=float)
    return float((f <= alpha + eps + 1e-12).mean()) if len(f) else float('nan')

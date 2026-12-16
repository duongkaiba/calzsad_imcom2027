"""CAL-ZSAD method: map readout and normal-only threshold calibration.

No labels from test images, learned parameters, or detector retraining are
required. Decision convention: image score >= threshold means anomaly.
Function bodies and defaults are preserved from the research implementation.
"""
import numpy as np

TAIL_RATIO = 0.01


def tail_image_score(maps, ratio=TAIL_RATIO):
    """Operational image score: mean of the top-`ratio` fraction of pixels.

    NOTE this is not the (1-ratio) percentile itself; it averages every pixel at
    or above that percentile. Keep the two distinct in tables and text.
    """
    flat = maps.reshape(len(maps), -1).astype(np.float32)
    q = np.quantile(flat, 1.0 - ratio, axis=1, keepdims=True)
    m = flat >= q
    return (flat * m).sum(1) / np.clip(m.sum(1), 1, None)


def min_feasible_alpha(K):
    """Finest false-positive level a K-sample order statistic can target."""
    return 1.0 / (K + 1)


def is_feasible(K, alpha):
    """True iff alpha can be targeted with K calibration normals."""
    return alpha >= min_feasible_alpha(K) - 1e-12


def conformal_threshold(ref, alpha):
    """Conformal upper order statistic from calibration normals `ref`.

    Returns (t, feasible). When alpha < 1/(K+1) the rule degenerates to max(ref)
    and the realized level is NOT alpha; callers must report `feasible=False`
    instead of describing the result as targeting alpha.
    """
    ref = np.asarray(ref, dtype=float)
    K = len(ref)
    m_raw = int(np.ceil((K + 1) * (1.0 - alpha)))
    m = min(m_raw, K)
    return float(np.sort(ref)[m - 1]), bool(m_raw <= K)

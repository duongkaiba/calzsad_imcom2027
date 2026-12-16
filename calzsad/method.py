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


class CALZSAD:
    """Normal-only operating-point calibrator for a frozen anomaly detector.

    Thin stateful wrapper around `tail_image_score` and `conformal_threshold`.
    No detector weights are updated and no anomaly labels are used.
    """

    def __init__(self, alpha=0.05, tail_ratio=TAIL_RATIO, strict=False):
        self.alpha = float(alpha)
        self.tail_ratio = float(tail_ratio)
        self.strict = bool(strict)
        self.threshold_ = None
        self.feasible_ = None
        self.n_calibration_ = None

    def score(self, maps):
        """Convert anomaly maps `[N, H, W]` into image-level tail scores."""
        return tail_image_score(np.asarray(maps), ratio=self.tail_ratio)

    def fit_scores(self, normal_scores):
        """Calibrate the class threshold from 1D normal calibration scores."""
        scores = np.asarray(normal_scores, dtype=float)
        if scores.ndim != 1 or len(scores) == 0:
            raise ValueError("normal_scores must be a non-empty 1D array")
        threshold, feasible = conformal_threshold(scores, self.alpha)
        if self.strict and not feasible:
            raise ValueError(
                f"alpha={self.alpha} is infeasible for K={len(scores)} "
                f"(minimum feasible alpha is {min_feasible_alpha(len(scores)):.6g})"
            )
        self.threshold_ = threshold
        self.feasible_ = feasible
        self.n_calibration_ = int(len(scores))
        return self

    def fit(self, normal_maps):
        """Calibrate the class threshold from normal anomaly maps `[K, H, W]`."""
        return self.fit_scores(self.score(normal_maps))

    def predict_scores(self, scores):
        """Apply the calibrated threshold (`score >= threshold_`) to 1D scores."""
        if self.threshold_ is None:
            raise RuntimeError("CALZSAD must be fitted before calling predict")
        return np.asarray(scores, dtype=float) >= self.threshold_

    def predict(self, maps):
        """Score test anomaly maps `[N, H, W]` and return boolean decisions."""
        return self.predict_scores(self.score(maps))

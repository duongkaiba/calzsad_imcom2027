"""CAL-ZSAD: normal-only image-level calibration for frozen detectors.

The deployable method is in calzsad.method; experiment-only utilities and
label-based references are in calzsad.evaluation.
"""
from .method import (
    CALZSAD,
    conformal_threshold,
    is_feasible,
    min_feasible_alpha,
    tail_image_score,
)

__all__ = [
    "CALZSAD",
    "tail_image_score",
    "conformal_threshold",
    "is_feasible",
    "min_feasible_alpha",
]

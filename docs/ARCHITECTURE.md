# CAL-ZSAD module architecture

CAL-ZSAD is an image-level operating-point calibration method, not a new neural
network. A pretrained detector stays frozen. CAL-ZSAD reads its anomaly maps,
computes one score per image, and chooses one decision threshold per target
class from normal calibration images. There is no CAL-ZSAD training loop or
learned model checkpoint.

## Method data flow

```mermaid
flowchart TD
    A[Target-class normal calibration images] --> B[Frozen detector]
    B --> C[Normal anomaly maps]
    C --> D[Top-1-percent tail scores]
    D --> E[K normal calibration scores]
    E --> F[Conformal upper order statistic]
    F --> G[Class-specific threshold and feasibility flag]
    H[Test images] --> I[Same frozen detector]
    I --> J[Test anomaly maps]
    J --> K[Same tail-score readout]
    K --> L[Score greater than or equal to threshold]
    G --> L
    L --> M[Normal or anomaly decision]
```

Test labels are not used to choose the deployable threshold. They are supplied
only to evaluation code to measure FPR, precision, recall, F1 and oracle
comparators. The label-based oracle is a diagnostic reference, not the method's
inference path.

## Where each part lives

| Responsibility | Module and function |
|---|---|
| Stateful calibrator API (`fit`, `score`, `predict`) | `calzsad/method.py::CALZSAD` |
| Convert detector maps into image scores | `calzsad/method.py::tail_image_score` |
| Stable class-specific calibration sampling for experiments | `calzsad/evaluation.py::calibration_rng`, `draw_calibration` |
| Threshold and finite-sample feasibility | `calzsad/method.py::conformal_threshold`, `is_feasible`, `min_feasible_alpha` |
| Evaluate a fixed threshold with the paper's tie convention | `calzsad/evaluation.py::operating_point` |
| Class-level aggregation and compliance diagnostics | `calzsad/evaluation.py::aggregate_classes`, `compliance_at` |
| Label-based comparison, not deployable calibration | `calzsad/evaluation.py::budget_oracle_threshold`, `realized_oracle_threshold`, `recall_ceiling` |
| Load detector prediction dumps | `calzsad/data.py::load_classes` |
| Ranking metrics reported as benchmark context | `calzsad/metrics.py` |
| External paths and dataset locations | `calzsad/config.py` |
| Metadata preparation for calibration images | `calzsad/metadata.py`, `scripts/23_make_calib_meta.py`, `scripts/26_make_ad2_meta.py` |
| Run evaluation over classes, K, alpha and calibration seeds | `scripts/21_operational.py::eval_class`, `run_config`, `main` |
| Print operational summaries | `scripts/22_operational_report.py` |

Score readout, threshold and feasibility live in **`calzsad/method.py`**.
Sampling, operating-point metrics, class aggregation and label-based references
live in **`calzsad/evaluation.py`**. The scripts orchestrate experiments rather
than defining another architecture. The refactor preserves all 17 original
function definitions, including their arguments, defaults and calculations.
Source provenance and the module mapping are recorded in `core-provenance.json`.

```text
calzsad/
    __init__.py       Public method API
    method.py         Proposed CAL-ZSAD method
    evaluation.py     Experimental sampling, metrics and oracle references
    metrics.py        Image and pixel ranking metrics
    data.py           Prediction dump loading
    config.py         Portable paths
    metadata.py       Medical-image metadata preparation
```

## Score readout

For each image, flatten its anomaly map and take the 99th percentile. Average
**all pixels at or above that percentile**, including ties. This is the actual
implementation of the paper's top-1% tail readout; it is not simply the 99th
percentile value, nor a fixed-count top-k when ties occur.

Calibration and test maps use the same score readout. The detector's original
image-level score is retained only as a baseline readout in the experiments.

## Threshold and decision

Sort the K normal calibration scores increasingly. The nominal one-based rank
is `ceil((K + 1) * (1 - alpha))`. `conformal_threshold` returns the score at
that rank and a feasibility flag. If the rank exceeds K, it returns the maximum
normal calibration score and marks the requested level infeasible. Callers must
not describe an infeasible setting as having achieved its requested budget.

An image is declared anomalous when its score is **greater than or equal to**
the threshold. Keeping this tie rule matters when scores repeat. The primary
paper point is K=20 and alpha=0.05; MVTec AD 2 uses K=19.

## Minimal use of the method

```python
from calzsad import CALZSAD

# Inputs come from the same frozen detector and the same target class.
# normal_maps: [K, H, W], all normal, separate from test images.
# test_maps: [N, H, W].
cal = CALZSAD(alpha=0.05).fit(normal_maps)
if not cal.feasible_:
    raise ValueError("Insufficient calibration images for this nominal budget")
is_anomaly = cal.predict(test_maps)
```

`CALZSAD` is a thin wrapper around the functional primitives
`calzsad.method.tail_image_score` and `calzsad.method.conformal_threshold`
(which can also be called directly). Pass `strict=True` to raise `ValueError`
automatically when `alpha < 1 / (K + 1)`.

The variables in this example are detector outputs supplied by the caller, not
bundled example research data. For full evaluation and split rules, follow
[REPRODUCING.md](REPRODUCING.md).

## Boundaries of the architecture

- Calibration uses normal target-class images. It is not target-data-free.
- No gradient updates or new detector weights are introduced by CAL-ZSAD.
- Threshold calibration is image-level. It does not calibrate pixel decisions.
- Nominal finite-sample calibration does not guarantee empirical compliance
  under distribution shift. The paper evaluates this limitation explicitly.
- Detector adapters and metrics are separate from the deployable score and
  threshold computation.

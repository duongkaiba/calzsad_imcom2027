# CAL-ZSAD

### Normal-Only Operating-Point Calibration for Frozen Zero-Shot Anomaly Detectors

**Duong Nguyen · Nhan Thi Cao | Accepted at IMCOM 2027**

[Paper source](docs/camera_ready.tex) · [Reproduce](docs/REPRODUCING.md) · [Module architecture](docs/ARCHITECTURE.md) · [Citation](CITATION.cff) · [License](LICENSE)

**A frozen detector, K normal images, one decision threshold per target class.**
No detector retraining or anomaly labels are required for calibration.

## Architecture

![CAL-ZSAD calibration and inference architecture](assets/figures/architecture.png)

Calibration runs once per class. Inference uses the same score readout and the
stored threshold. The method lives in **`calzsad/method.py`** (`CALZSAD`,
`tail_image_score`, `conformal_threshold`). See the
[function map](docs/ARCHITECTURE.md).

## Results

![Class-wise false-positive rates for four frozen detectors](assets/figures/perclass_fpr.png)

**27 target classes · 6 datasets · K=20 · 5% budget · 8 calibration draws**

| Frozen detector | Macro FPR (%) | Compliance (%) | Macro F1 (%) |
|---|---:|---:|---:|
| WinCLIP | 5.3 | 70.4 | 31.2 |
| AnomalyCLIP | 5.1 | 72.2 | 71.5 |
| AdaCLIP | 5.7 | 69.9 | 65.0 |
| AA-CLIP | 6.5 | 61.6 | 66.5 |

A low average FPR can hide class-wise failures. Compliance uses a 2-point
tolerance. Bars average each class over draws; table compliance is computed
within each draw, then averaged. [Reference data](results/paper/) · [Protocol](docs/REPRODUCING.md)

## Why calibrate each class?

![The same anomaly score can imply opposite decisions across classes](assets/figures/threshold_meaning.png)

The same score, 0.7, falls below the hazelnut threshold but above the carpet
threshold. One numerical threshold does not mean one false-positive rate.

## Quick start

Verify the reported tables on CPU without datasets or detector checkpoints:

```bash
git clone https://github.com/duongkaiba/calzsad_imcom2027.git
cd calzsad_imcom2027
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/30_verify_paper_numbers.py
```

For raw-image inference, configure `configs/paths.local.yaml` from the
[example](configs/paths.example.yaml), then follow
[Reproducing the paper](docs/REPRODUCING.md) and [Detector setup](docs/THIRD_PARTY.md).

## Code and validation

| Path | Contents |
|---|---|
| `calzsad/method.py` | CAL-ZSAD score readout and normal-only threshold |
| `calzsad/evaluation.py` | Sampling, operating-point metrics and oracle references |
| `calzsad/` | Named method package, data loading and configuration |
| `scripts/` | Detector adapters, evaluation and paper checks |
| `results/paper/` | Reference evidence; new runs write to `outputs/` |
| `tests/` | CPU unit and integration checks |

**12 tests passed; 240 numerical comparisons, 0 mismatches.** These verify the
core and recorded evidence, not a full rerun of GPU inference.
[Validation details and remaining limits](docs/VALIDATION.md).

## Citation and license

Use [CITATION.cff](CITATION.cff) to cite the accepted paper.
Original code uses the custom [CAL-ZSAD Academic Research License](LICENSE).
Eligible noncommercial academic use is permitted. Commercial-entity use,
including internal research or evaluation, requires a separate written license.
Third-party terms remain separate. This is source-available, not open source.

# CAL-ZSAD

**Normal-Only Operating-Point Calibration for Frozen Zero-Shot Anomaly Detectors**  
Duong Nguyen and Nhan Thi Cao · Accepted at IMCOM 2027

CAL-ZSAD turns a frozen anomaly detector's scores into an image-level decision
at a prescribed false-positive budget. It uses normal calibration images from
the target class, without anomaly labels or detector retraining. The operating
point uses a top-1% anomaly-map readout and a conformal upper order statistic.
Class-wise false-positive reliability, rather than ranking accuracy alone, is
the focus of the evaluation.

This repository contains the method, detector adapters, evaluation code, and
reference evidence for the accepted camera-ready paper. It is a curated release;
early research prototypes are not the method implemented here.

## Method architecture

The CAL-ZSAD method is implemented in **`lib/operational.py`**. It is a
training-free calibration module, not a new neural network:

```text
Frozen detector maps -> tail image scores -> threshold from K normal scores
Test image score >= class threshold -> anomaly decision
```

`tail_image_score` defines the readout; `conformal_threshold` selects the
normal-only threshold and reports feasibility. `scripts/21_operational.py`
orchestrates the evaluation. See [ARCHITECTURE.md](docs/ARCHITECTURE.md) for the
data-flow diagram, function map, split boundaries and a minimal API example.

## Quick start: check the paper results on CPU

Python 3.12 is the recorded research runtime. No dataset, GPU, detector checkout,
or checkpoint is needed for these commands:

```bash
git clone https://github.com/duongkaiba/calzsad_imcom2027.git
cd calzsad_imcom2027
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/30_verify_paper_numbers.py
```

The verifier compares the machine-checkable camera-ready tables and selected
prose values with the bundled CSVs. It exits nonzero on mismatches or missing
required evidence. This checks the reported numbers; it does **not** rerun
inference from raw images or certify every sentence in the paper.

## Run from detector predictions or raw images

See [REPRODUCING.md](docs/REPRODUCING.md) for split roles, exact commands and the
mapping from paper sections to scripts. Detector setup, observed upstream
revisions, patches and current limitations are in
[THIRD_PARTY.md](docs/THIRD_PARTY.md).

Copy `configs/paths.example.yaml` to `configs/paths.local.yaml` and set your
dataset, checkpoint and detector paths. Relative paths resolve from this
release's root. `CALZSAD_CONFIG=/path/to/config.yaml` selects another file.
Input directories are never created by merely reading configuration.

The paper uses the **full train-normal pool** for the primary datasets, and
**validation** for MVTec AD 2 calibration. Evaluation uses the full test split
(or AD 2 `test_public`). Omitting `--cal_root` in the evaluation script invokes
an older test-carve mode; do not use that mode to reproduce the paper.

## Layout

| Path | Purpose |
|---|---|
| `lib/operational.py` | Image-level readout, calibration, operating points and aggregation |
| `lib/data.py`, `lib/metrics.py` | Prediction loading and evaluation metrics |
| `lib/config.py` | Portable path configuration |
| `scripts/01_*`, `02_*`, `03_*`, `19_*` | Adapters for AA-CLIP, AnomalyCLIP, AdaCLIP and WinCLIP |
| `scripts/21_*` through `38_*` | Selected paper evaluation and analysis scripts, with original numbering |
| `patches/` | Required modifications to detector checkouts |
| `results/paper/` | Reference evidence; preserve these files when rerunning experiments |
| `outputs/` | New results, excluded from Git |
| `docs/camera_ready.tex` | Accepted LaTeX source used as the numerical verification target |
| `docs/core-provenance.json` | Source revision and hashes of unchanged scientific core files |
| `tests/` | CPU checks for calibration, decision and aggregation conventions |

The LaTeX file is included as a verification input, not as a complete camera-ready
build bundle. It references paper figures and the IEEE class outside this release.

## Scope and reproducibility status

- Image-level operational calibration is the method; pixel ranking results are
  benchmark context, not pixel-level threshold calibration.
- A small calibration pool imposes a finite-sample floor on the requested budget.
  Normal-only calibration does not guarantee empirical FPR compliance under shift.
- New runs write outside `results/paper/` by default.
- See [VALIDATION.md](docs/VALIDATION.md) for checks actually run and those still
  requiring raw inputs and detector weights. The frozen raw prediction dumps
  are not bundled with this release.

## Citation and licensing

Citation metadata is in [CITATION.cff](CITATION.cff). Publication DOI and page
numbers are omitted until available. Third-party software and weights retain
their own terms. Original CAL-ZSAD code is provided under the custom
[CAL-ZSAD Academic Research License](LICENSE): eligible noncommercial academic
research and teaching are permitted; use by, for, or on behalf of a commercial
entity, including internal research or evaluation, requires a separate written
license. This is source-available research code, not an open-source release.
These restrictions do not relicense third-party material or the paper.

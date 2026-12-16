# Reproducing the camera-ready paper

Run commands from the repository root in the activated environment. This guide
separates numerical verification, regeneration from prediction dumps, and raw
image inference. The latter two require inputs not distributed here.

## 1. Verify reported values without raw data

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/30_verify_paper_numbers.py
sha256sum --check docs/paper-evidence.sha256
```

This uses `results/paper/` and `docs/camera_ready.tex`. To compare newly generated
results with the same paper, use:

```bash
python scripts/30_verify_paper_numbers.py --results-dir outputs/results
```

It requires all expected files, including supporting analyses. A partial run is
not a reproduction of the full evidence package. The included LaTeX is a
verification target. Paper figure PDFs are bundled in `assets/figures/source/`;
the IEEE class and a complete LaTeX build layout are not bundled.

## 2. Configure external inputs

```bash
cp configs/paths.example.yaml configs/paths.local.yaml
```

Set `data_root`, `dataset_paths`, detector repositories and checkpoint paths.
The example dataset mappings preserve the research layout; adapt them to your
actual downloads, particularly the medical dataset subdirectories. No datasets,
raw prediction dumps or model checkpoints are included. See THIRD_PARTY.md for
upstream setup and its unresolved AA-CLIP version provenance.

The minimal table-verification environment does not install PyTorch. For map
regeneration and the original interpolation behavior, use the inference
requirements and a PyTorch build compatible with your GPU:

```bash
python -m pip install -r requirements/inference.txt
```

`requirements/research-environment.txt` records the old research environment;
it is not a tested portable installation recipe. The release's minimal CPU
validation environment is recorded separately in `requirements/verification.lock.txt`.

## 3. Preserve the paper protocol

| Item | Paper setting |
|---|---|
| Primary readout | Mean of all map pixels at or above the 99th percentile, including ties |
| Calibration | Class-specific upper order statistic of K normal scores |
| Primary operating point | K=20, alpha=0.05, eight calibration seeds |
| Decision | Score greater than or equal to threshold |
| Compliance diagnostic | FPR ≤ alpha + 0.02; 0.01 sensitivity |
| Primary pool | Full train-normal pool, not a 160-image cap |
| Primary evaluation | Full test split; no test normals carved out for calibration |
| AD 2 | Validation calibration; test_public evaluation; K=19; private splits excluded |
| Aggregation | Class-level metrics; per-dataset summaries weighted by class count |

Do not describe finite-sample or distribution-shift compliance as a guaranteed
empirical false-positive rate. A K-sample calibration has a finest nominal
level 1/(K+1); infeasible configurations are marked rather than silently claimed.
Source-domain VisA is excluded by the operational evaluation configuration.
Dataset aliases and the detector-specific checkpoint exclusions in the adapters
must be preserved.

## 4. Regenerate primary tables from existing prediction dumps

Expected layout:

```text
dumps/<detector>/<dataset>/<class>[_epochN].npz
dumps_cal_full/<detector>/<dataset>/<class>[_epochN].npz
```

Each NPZ contains `preds`, `preds_image`, `labels` and `masks`. Calibration labels
must all be zero. `preds` are anomaly maps; the operational readout is recomputed
from maps rather than substituted by a detector's original image score.

```bash
for model in winclip anomalyclip adaclip aaclip; do
  python scripts/21_operational.py --model "$model" --cal_root dumps_cal_full
  python scripts/24_calibration_size.py --model "$model" --cal_root dumps_cal_full
done
python scripts/22_operational_report.py
python scripts/28_tail_ablation.py --cal_root dumps_cal_full
python scripts/31_pool_size_sensitivity.py --capped_root dumps_cal --full_root dumps_cal_full
python scripts/32_evidence_audit.py
python scripts/37_threshold_rules.py --cal_root dumps_cal_full
```

The shipped defaults write to `outputs/results`. Inspect the class counts and
pool audits before comparing tables. Omitted/missing classes must not be treated
as a successful full reproduction. The scripts retain research-era skip behavior
for missing classes; the paper verifier checks the expected evidence files.

Pool-size sensitivity also requires a separately generated 160-image capped
pool under `dumps_cal`; skip that analysis until both pools are available.

For MVTec AD 2, first run `26_make_ad2_meta.py`, then dump both `ad2-calib` and
`ad2-testpub` with each adapter, as described below. The generated condition
index must correspond to the exact order of the dumped test images.

```bash
python scripts/29_ad2_shift.py --cal_root dumps_cal_full
```

## 5. Generate prediction dumps from raw images

Configure and patch the detector checkouts first. Use separate disposable
checkouts: metadata builders write metadata, AA-CLIP writes a configuration,
and inference adapters may create helper scripts and cache/checkpoint aliases
inside those repositories. Do not point them at an unrelated active checkout.

Create the full primary calibration pool:

```bash
python scripts/23_make_calib_meta.py --cap 0 --name calib-normal-full
```

This produces AA-CLIP JSONL `calib-normal-full.jsonl` and the matching
AnomalyCLIP/AdaCLIP JSON `meta_calib_normal_full.json` at the dataset roots.
The adapter commands for the calibration pool are:

```bash
python scripts/01_inference_aaclip.py --meta calib-normal-full --dump_root dumps_cal_full
python scripts/19_dump_winclip.py --meta calib-normal-full --dump_root dumps_cal_full
python scripts/02_dump_anomalyclip.py --meta meta_calib_normal_full.json --dump_root dumps_cal_full
python scripts/03_dump_adaclip.py --meta meta_calib_normal_full.json --dump_root dumps_cal_full
```

Run the same adapters with their default test metadata and configured dump root
for the primary test split. Ensure the test metadata enumerates the intended
full split; it is not generated automatically for every external dataset layout.

For AD 2, run:

```bash
python scripts/26_make_ad2_meta.py --probe
python scripts/26_make_ad2_meta.py
```

For AA-CLIP and WinCLIP select `--meta ad2-calib` / `--meta ad2-testpub` with
`--datasets MVTecAD2`. For AnomalyCLIP select `--meta meta_ad2_calib.json` /
`--meta meta_ad2_testpub.json` and `--datasets MVTecAD2`. For AdaCLIP the metadata
names are the same JSON names, but use `--datasets mvtecad2`. Put calibration
outputs under `--dump_root dumps_cal_full`; use the configured `dumps` for test.

The adapters retain the original detector settings and checkpoint selection.
The setup commands have not been validated by full GPU inference in this release.
Missing historical checkpoint hashes and the unknown AA-CLIP upstream revision
are documented in THIRD_PARTY.md rather than replaced by guessed values.

## 6. Script-to-evidence map

| Paper component | Script / evidence |
|---|---|
| Main operating point | `21_operational.py`; `operational_main_*_caltrain.csv` |
| Readout comparison | `28_tail_ablation.py`; `tail_ablation*.csv` |
| Threshold-rule comparison and tail-ratio sweep | `37_threshold_rules.py`; `reviewer_response/threshold_rules*`, `rho_sweep*` |
| Calibration size and exchangeability diagnostics | `24_calibration_size.py`; `calsize*`, `exchangeability*` |
| Finite-sample explanation | `35_finite_sample_null.py`; `reviewer_response/null_*`, `variance_decomposition*`, `draw_variance_large_n.csv` |
| Grouping diagnostic | `36_shift_group_null.py`; `reviewer_response/shift_group_null*` |
| AD 2 operating points and null | `29_ad2_shift.py`, `38_ad2_null.py`; `ad2_*`, `reviewer_response/ad2_null.csv` |
| Pool-size sensitivity | `31_pool_size_sensitivity.py`; `pool_size_sensitivity*` |
| Ranking context / AUPRO validation | `33_pixel_benchmark.py`, `34_validate_aupro.py` |

The null scripts read the preserved `results/paper/frozen_image_level/`
geometry and write fresh simulations to `outputs/results/reviewer_response/`.
They can run without GPUs, but simulations are not part of the quick smoke test:

```bash
python scripts/35_finite_sample_null.py
python scripts/36_shift_group_null.py
python scripts/38_ad2_null.py
```

Keep reference and regenerated results separate. Do not overwrite paper CSVs to
make a comparison pass.

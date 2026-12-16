# Frozen image-level evidence package

Snapshot taken after the three reviewer-critical checks were resolved. Scope is
**image-level operational calibration only**: no pixel-level threshold
calibration, no Dice, no pixel operating point. The pixel files here are ranking
metrics reported as benchmark context and are invariant to the calibration,
because CAL-ZSAD does not modify the anomaly map.

`VERIFIER_OUTPUT.txt` is the output of `scripts/30_verify_paper_numbers.py` at
freeze time: 178 checks, 0 mismatches. That verifier greps the numbers out of the
manuscript and compares THOSE against the CSVs, which is the check that catches a
stale table; comparing its own constants against the CSVs does not.

Two sanity checks were resolved before this freeze.

**Clustering key.** The clustered Spearman has 100 observations over 25 class
clusters, balanced at 4 rows each: 25 classes because the K sweep is restricted
to classes whose calibration pool supports K=80, times 4 detectors. It briefly
reported 28 clusters, because the key was the bare class name and the medical
classes leave the dumps as `Brain` from WinCLIP/AA-CLIP and `brain` from
AnomalyCLIP/AdaCLIP, splitting one real class into two. The key is now
`(dataset, lowercased class name)`, verified free of cross-dataset collisions.
rho = -0.477, 95% CI [-0.628, -0.287]; the conclusion did not move.

**AUPRO.** `aupro_validation.csv` compares `lib.metrics.aupro` against an
independently written exact-threshold reference on seven cases spanning all four
detectors and both map sizes: agreement is 0.0000 to displayed precision. The
same table shows the original score-uniform grid was wrong in SAMPLING, not in
definition -- densified to 2e4 thresholds it converges to the reference on five
of seven cases, failing only on the two AdaCLIP cases whose score distribution is
extreme.

## Protocol

| | |
|---|---|
| Calibration pool | **full** train-normal split, no cap (`dumps_cal_full`) |
| Evaluation | full test split, nothing carved out |
| Classes | 27 over 6 target datasets; MVTec AD 2 reported separately (8 classes) |
| Image score | mean of the top-1% pixels of the anomaly map |
| Threshold | conformal upper order statistic, decision `s >= t` |
| Primary point | K=20, alpha=5%, 8 calibration seeds (K=19 on MVTec AD 2) |
| Compliance | eps=0.02 primary, 0.01 sensitivity; empirical diagnostic, not a guarantee |
| Aggregation | macro over classes (per-dataset rows weighted by class count) |
| Calibration draws | `draw_calibration(seed, class)`, stable across scripts |

## What each file answers

| File | Question |
|---|---|
| `operational_main_*_caltrain.csv` | the operating point, per dataset x score x K x alpha |
| `operational_perclass_*_caltrain.csv` | per (class, seed) draws at the primary point |
| `calsize_*.csv`, `calsize_perclass_*.csv` | does more calibration data buy reliability |
| `exchangeability_*.csv` | per-class direction and magnitude of the calibration-quantile deviation |
| `oracle_gap_by_compliance_{draws,classes}.csv` | the oracle gap split by whether the budget was respected |
| `spearman_robustness.json`, `spearman_by_detector.csv`, `shift_vs_dcompliance_pairs.csv` | shift magnitude vs change in compliance, with class-clustered uncertainty |
| `pool_size_sensitivity_*.csv` | what capping the calibration pool at 160 would have cost |
| `tail_ablation*.csv` | which readout of the anomaly map to build the operating point on |
| `ad2_*.csv`, `ad2_condition_index.json` | MVTec AD 2: per-condition operating point, condition audit, paired lighting test |
| `pixel_benchmark*.csv` | ranking metrics as benchmark context only |
| `aupro_validation.csv` | AUPRO against an independent exact-threshold reference |

## Three results that are easy to misread

**Oracle gap.** The headline table averages over all deployment draws, of which
only 62-72% respect the budget, and on the non-compliant ones the gap is negative
because the method outspends the constrained oracle. The interpretable number is
the compliant subset: **7.1-11.3** F1 points, not the mixed 2.8-5.2.

**Compliance versus K.** Aggregate compliance peaks around K=20-40 and then
falls, which reads as saturation but is a mixture: it rises monotonically to
93-97% where the calibration normals stay exchangeable and falls to zero where
they do not. More calibration data reduces the variance of the threshold
estimate, not its bias.

**MVTec AD 2 lighting.** Lighting does move the score -- AdaCLIP measurably, on
paired images of the same physical sample -- but every effect is at most 0.13 IQR
and none of it moves the operating point. A test pooled across classes finds no
effect at all because between-class variance swamps it; the paired test finds it.
Both measurements are needed, and neither alone supports a conclusion.

## Not in scope here

Pixel-level calibration (needs a group/image-level conformal construction),
MVTec AD 2 private-server splits, figures, and the legacy F1-max oracle.

# Paper reference results

`paper/` contains the image-level operational-calibration tables and supporting
analyses selected from the research repository. These files are reference
outputs, not regenerated predictions. New evaluation runs write to `outputs/`.

- Top-level CSV/JSON: current operational tables and supporting diagnostics.
- `frozen_image_level/`: earlier frozen evidence used as input geometry for the
  finite-sample null simulations; retained separately and not relabelled as the
  final camera-ready tables.
- `reviewer_response/`: finite-sample null, threshold-rule and readout-sweep
  analyses used in the final camera-ready manuscript.

The camera-ready verification target is `docs/camera_ready.tex`. Its table and
prose checks use the current top-level results and `reviewer_response/` as in
the research verifier. Earlier prototype Platt/EVT, v1/v2 experiment result
folders are not part of this release. Pixel ranking tables are context only;
the proposed operating-point calibration is image-level, not pixel-level.

`docs/paper-evidence.sha256` records every reference artifact. CSV verification
checks reported numbers; it does not regenerate detector inference.

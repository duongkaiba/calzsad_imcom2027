# Release validation

Validated on 16 December 2026. This report distinguishes code and numerical
verification from full detector reproduction. It is not a claim that the
complete image-to-paper experiment has been rerun.

## Completed checks

| Check | Result |
|---|---|
| Scientific core preservation | All 17 original operational functions retain identical ASTs after splitting into `calzsad/method.py` and `calzsad/evaluation.py`; data, metrics and metadata files remain byte-identical to their research sources. Provenance is recorded in `core-provenance.json` |
| Reference evidence integrity | All 114 artifact checksums in `paper-evidence.sha256` matched |
| Camera-ready numerical verification | 240 comparisons, 0 mismatches, including reference-table sanity checks and the covered LaTeX values |
| Independent checkout | A separate local clone passed the verifier and all 12 tests using the newly installed minimal environment |
| Unit and integration checks | 12 passed: finite-sample boundary, tie decision, budget oracle, class-specific random draws, tail readout, class aggregation, CALZSAD wrapper API, path configuration, CLI relocation and missing-evidence failure |
| Original/release CLI regression | On the same explicit test fixture, both operational CSV outputs matched exactly, including per-class records across eight calibration seeds |
| Detector patches | Both patches applied to recorded upstream base files and reconstructed the research checkout's affected Python files byte for byte |
| Script syntax | All released Python scripts parsed |
| README typography | Root, patches and results README files contain no em dash or emoji |

The minimal environment was installed from `requirements.txt` in a new Python
3.12 virtual environment. Actual installed versions are recorded in
`requirements/verification.lock.txt`. The original research environment is
retained separately as provenance, not as a tested cross-machine recipe.

The CLI regression fixture is software test data, not research evidence. No
synthetic fixture is used to support a paper result. Raw images were not used
in this regression.

## Changes made for portability

- Replace server-specific detector and data locations with explicit YAML paths.
- Read configuration without creating data/checkpoint directories or requiring
  artifact symlinks. Create output directories only in writing commands.
- Keep new evaluation/simulation outputs outside `results/paper/`.
- Resolve calibration metadata through the configured AA-CLIP checkout.
- Make camera-ready verification independent of the old workspace layout and
  reject required evidence files that are missing.
- Preserve the scientific calculations, constants, score readout, random-draw
  rules, threshold conventions and metrics from the original core files.

The original research directory was not reorganized or modified. Early
Platt/EVT and versioned experimental pipelines remain there and were not copied
into this accepted-paper release.

## Not yet validated

- Full inference for four detector adapters on downloaded raw datasets.
- Exact historical checkpoint identity: original checkpoint files and hashes
  were not available at the old artifact location.
- Exact AA-CLIP upstream revision: the available snapshot has no independent
  Git history. Installing an arbitrary latest checkout is not certified as
  equivalent to that snapshot.
- Regeneration of all CSVs, null simulations and figures from raw predictions.
- A complete install of every detector's GPU dependencies on a second machine.

The released code paths and commands are documented, but these missing inputs
prevent an honest full end-to-end reproduction claim. New regenerated results
must be compared to the references; the references must not be edited to make a
run agree.

## License scope

The custom academic research license reflects the requested restriction:
commercial-entity use, including internal research and evaluation, requires a
separate written agreement. It is not a standard open-source license. Its
terms apply only to original CAL-ZSAD contributions; upstream components and
paper rights are retained separately. The custom wording has not received
independent legal review and does not guarantee enforceability in every setting.

## Named-package refactor

The former `lib/` package is replaced by `calzsad/`. Deployable functions are
in `method.py`; experiment-only sampling and label-based references are in
`evaluation.py`. Every script imports the appropriate module directly.
Historical source hashes remain recorded with their original paths; current
module hashes and the mapping are recorded separately. The paper CSVs, figure
assets, detector settings and numerical reference values are not changed.

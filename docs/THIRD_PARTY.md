# Detector setup and third-party notices

This repository does not bundle detector repositories, raw datasets or weights.
The CAL-ZSAD academic license applies to original CAL-ZSAD contributions only.
Upstream components and patch content retain their own terms; preserved license
notices are in `third_party_licenses/`. The paper is not relicensed as software.

## Upstream provenance

| Component | Upstream | Observed research revision | Upstream license |
|---|---|---|---|
| AA-CLIP | https://github.com/Mwxinnn/AA-CLIP | Not recoverable from the local non-Git snapshot | Apache-2.0 |
| AdaCLIP | https://github.com/caoyunkang/AdaCLIP | `b762ac40c3f33c77e7e513e48cb436f059d456da` plus patch | MIT |
| AnomalyCLIP | https://github.com/zqhang/AnomalyCLIP | `3911738c0867544f545a076ad78f3f11d9ecbfdf` plus patch | MIT |
| WinCLIP implementation | https://github.com/caoyunkang/WinClip | `a2ee822d77d01fb7beaed54314e61fe34d5027a4` | MIT |

These revision records describe the checkouts present in the research workspace,
not a fresh end-to-end inference validation. `upstream-snapshots.json` records
the observations. AA-CLIP's exact upstream revision and historical checkpoint
hashes are unresolved; no guessed commit is substituted. Installing arbitrary
latest AA-CLIP is not claimed to reproduce the recorded predictions exactly.

## Checkout and patch the recorded repositories

Use fresh checkouts under the configured paths. From the release root:

```bash
mkdir -p third_party
git clone https://github.com/caoyunkang/AdaCLIP.git third_party/AdaCLIP
git -C third_party/AdaCLIP checkout b762ac40c3f33c77e7e513e48cb436f059d456da
git -C third_party/AdaCLIP apply --check ../../patches/AdaCLIP.patch
git -C third_party/AdaCLIP apply ../../patches/AdaCLIP.patch

git clone https://github.com/zqhang/AnomalyCLIP.git third_party/AnomalyCLIP
git -C third_party/AnomalyCLIP checkout 3911738c0867544f545a076ad78f3f11d9ecbfdf
git -C third_party/AnomalyCLIP apply --check ../../patches/AnomalyCLIP.patch
git -C third_party/AnomalyCLIP apply ../../patches/AnomalyCLIP.patch

git clone https://github.com/caoyunkang/WinClip.git third_party/WinCLIP
git -C third_party/WinCLIP checkout a2ee822d77d01fb7beaed54314e61fe34d5027a4
```

For AA-CLIP, restore the matching research snapshot if available, or start from
the official repository and validate its `test.py`/adapter interface before
claiming a matched reproduction. Configure its location with `aaclip_repo`.
Do not copy machine-local virtual environments into the release.

The two supplied patches were applied to the recorded base files in temporary
Git directories during release validation. Their patched Python source files
matched the local research checkouts byte for byte. Cached bytecode and the
AdaCLIP tokenizer vocabulary are not part of those patches.

## What the patches change

- AdaCLIP: select metadata via `ADACLIP_META`, permitting a separate normal
  calibration pool without replacing the test metadata.
- AnomalyCLIP: select metadata via `ANOMALYCLIP_META`, derive class mappings
  from loaded metadata, and replace upstream machine-specific cache paths.

AdaCLIP's tokenizer vocabulary was a Git LFS pointer in the recorded checkout.
If that is still the case after checkout, obtain the real LFS object or copy
`bpe_simple_vocab_16e6.txt.gz` from the installed `open_clip` distribution to
`third_party/AdaCLIP/method/`. Validate it with `gzip -t` before inference.
The actual vocabulary remains subject to its upstream terms.

## Checkpoints and dependencies

- AA-CLIP: configure `aaclip_checkpoint` to the VisA-trained adapter directory
  containing `text_adapter.pth` and the image adapter. The script preserves the
  original pretrained backbone URL and adapter-selection behavior.
- AnomalyCLIP: configure `anomalyclip_checkpoint` to the required pretrained
  checkpoint, originally named `epoch_15.pth`.
- AdaCLIP: place `pretrained_mvtec_colondb.pth` and
  `pretrained_visa_clinicdb.pth` under the configured AdaCLIP `weights/`, or
  pass `--weights_dir`. The adapter preserves the detector-specific exclusions
  for datasets used to train each checkpoint.
- WinCLIP: the adapter uses the upstream CLIPAD implementation and pretrained
  CLIP backbone described in `19_dump_winclip.py`; first use may download it.

Obtain weights and model-specific dependencies from the corresponding upstream
project. The exact historical checkpoint contents are not bundled and their
hashes could not be verified because the old checkpoint directory is unavailable.
Raw inference has therefore not been rerun for this release.

## Data and metadata

Download datasets from their original providers and follow their terms.
Do not upload the datasets or credentials to this repository. Configure the
paths explicitly, then create calibration metadata with `--cap 0` for the paper's
full normal pool. Metadata builders can write files inside dataset directories;
keep a separate working copy if those directories must be immutable.

The MVTec AD 2 condition index is an ordering contract, not merely a list of
conditions. Regenerate it together with test metadata, and retain the index
matching the prediction dump rather than mixing it with an unrelated run.

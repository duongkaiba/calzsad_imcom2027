# Required detector patches

Apply these patches to the recorded upstream revisions, using fresh checkouts.
Commands and attribution are in [THIRD_PARTY.md](../docs/THIRD_PARTY.md).

- `AdaCLIP.patch`: separate calibration/test metadata through `ADACLIP_META`.
- `AnomalyCLIP.patch`: `ANOMALYCLIP_META`, metadata-derived class mapping and
  portable upstream cache paths.

Patches are retained byte-for-byte from the research workspace. They contain
upstream source context and modifications; upstream license terms apply to the
corresponding material. The separate CAL-ZSAD license does not override them.

Do not apply a patch twice. `git apply --check` should succeed on the unmodified
recorded revision before applying it. The AdaCLIP BPE vocabulary requires the
real LFS object or equivalent upstream vocabulary, not a text patch.

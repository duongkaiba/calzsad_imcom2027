# Camera-ready figures

The three source PDFs are copied unchanged from the accepted IMCOM 2027
camera-ready figure bundle. PNGs are rendered with Poppler for GitHub display:

```bash
bash scripts/export_readme_figures.sh
```

The figure content has not been redrawn or changed. `architecture.png` is the
method diagram; `threshold_meaning.png` motivates class-specific thresholds;
`perclass_fpr.png` reports class-wise results averaged over eight calibration
draws. In the paper table, compliance and worst FPR are computed within each
draw and averaged afterwards; these are different statistics from counting
bars in the class-averaged figure.

These paper figures retain their applicable author/publication and source-image
rights; the software license does not relicense third-party visual material.

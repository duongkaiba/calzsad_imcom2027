#!/usr/bin/env bash
# Render bundled camera-ready PDF figures for GitHub's README.
set -euo pipefail
release_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
figure_source="${1:-$release_root/assets/figures/source}"
figure_output="$release_root/assets/figures"
command -v pdftoppm >/dev/null || { echo 'Install Poppler (pdftoppm) to render figures.' >&2; exit 1; }
mkdir -p "$figure_output"
pdftoppm -png -singlefile -scale-to 2200 "$figure_source/calzsad_architecture_paper.pdf" "$figure_output/architecture"
pdftoppm -png -singlefile -scale-to 1800 "$figure_source/fig1_threshold_meaning.pdf" "$figure_output/threshold_meaning"
pdftoppm -png -singlefile -scale-to 1800 "$figure_source/fig2_perclass_fpr.pdf" "$figure_output/perclass_fpr"

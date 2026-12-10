#!/usr/bin/env bash
# Build the arXiv upload package: paper/arxiv.zip with main.tex, main.bbl and the figures.
# arXiv compiles the LaTeX itself but does not run BibTeX, so the generated main.bbl is included.
# Usage (from paper/): bash make_arxiv.sh
set -euo pipefail
cd "$(dirname "$0")"

cp ../results/figures/data_scaling.pdf ../results/figures/equal_cost.pdf ../results/figures/aloha_resolution.pdf figures/
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex > /dev/null

rm -rf arxiv arxiv.zip
mkdir -p arxiv/figures
cp main.tex main.bbl arxiv/
cp figures/architecture.tex figures/diffusion_policy.tex figures/pusht_observations.pdf \
   figures/data_scaling.pdf figures/equal_cost.pdf figures/aloha_resolution.pdf arxiv/figures/

# Check that the package compiles on its own, the way arXiv will build it (pdflatex, no BibTeX)
(cd arxiv && pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null \
          && pdflatex -interaction=nonstopmode -halt-on-error main.tex > build.log) \
  || { echo "package does not compile; see paper/arxiv/build.log"; exit 1; }
grep -q "undefined" arxiv/main.log && { echo "undefined references in the package"; exit 1; }
rm -f arxiv/*.aux arxiv/*.log arxiv/*.out arxiv/main.pdf arxiv/build.log

(cd arxiv && zip -qr ../arxiv.zip .)
echo "paper/arxiv.zip ready: $(unzip -l arxiv.zip | tail -1)"
latexmk -c > /dev/null

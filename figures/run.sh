#!/usr/bin/env bash
# The 30 panels of the 18 figures of the article, one PDF per panel, written into this folder.
# Needs the outputs of all the other folders except wardell_comparison.  Seconds.
set -euo pipefail
cd "$(dirname "$0")"

python3 make_article_figures.py

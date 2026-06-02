#!/bin/bash
set -e

cd "$(dirname "$0")"

MAIN="agentjet_tech_report"

xelatex -interaction=nonstopmode "$MAIN.tex"
bibtex "$MAIN"
xelatex -interaction=nonstopmode "$MAIN.tex"
xelatex -interaction=nonstopmode "$MAIN.tex"

echo "Done: $MAIN.pdf"

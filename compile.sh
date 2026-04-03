#!/bin/bash
set -e

cd "$(dirname "$0")"

MAIN="agentjet_tech_report"

pdflatex -interaction=nonstopmode "$MAIN.tex"
bibtex "$MAIN"
pdflatex -interaction=nonstopmode "$MAIN.tex"
pdflatex -interaction=nonstopmode "$MAIN.tex"

echo "Done: $MAIN.pdf"

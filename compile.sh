#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"

MAIN="agentjet_tech_report"
XELATEX_FLAGS=(-interaction=nonstopmode -halt-on-error -file-line-error)

if ! command -v xelatex >/dev/null 2>&1; then
  for texbin in "$HOME/texlive2026/bin/x86_64-linux" "$HOME/.TinyTeX/bin/x86_64-linux"; do
    if [ -x "$texbin/xelatex" ]; then
      export PATH="$texbin:$PATH"
      break
    fi
  done
fi

command -v xelatex >/dev/null 2>&1 || {
  echo "Error: xelatex was not found. Install TeX Live with XeLaTeX support or add it to PATH." >&2
  exit 127
}

command -v bibtex >/dev/null 2>&1 || {
  echo "Error: bibtex was not found. Install TeX Live BibTeX support or add it to PATH." >&2
  exit 127
}

xelatex "${XELATEX_FLAGS[@]}" "$MAIN.tex"
bibtex "$MAIN"
xelatex "${XELATEX_FLAGS[@]}" "$MAIN.tex"
xelatex "${XELATEX_FLAGS[@]}" "$MAIN.tex"

echo "Done: $MAIN.pdf"

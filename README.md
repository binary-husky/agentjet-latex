# AgentJet LaTeX

This repository contains the LaTeX source for:

**AgentJet: A Flexible Swarm Training Framework for Agentic Reinforcement Learning**

The main entry point is [`agentjet_tech_report.tex`](agentjet_tech_report.tex).

## Build

The paper is built with XeLaTeX and BibTeX:

```bash
./compile.sh
```

The build script runs:

1. `xelatex`
2. `bibtex`
3. `xelatex`
4. `xelatex`

It also enables `-halt-on-error` and `-file-line-error` so LaTeX failures stop the build with actionable file and line information.

## Requirements

Use a TeX Live installation that includes XeLaTeX, BibTeX, and the LaTeX packages used by the paper, including:

- `xeCJK`
- `fontspec`
- `tcolorbox`
- `tikz` / `pgf`
- `algorithm`
- `algorithmic`
- `natbib`
- `subcaption`
- `booktabs`
- `multirow`

The document uses the CJK font `WenQuanYi Micro Hei`. Install that font or adjust the font settings in `agentjet_tech_report.tex` if your environment does not provide it.

If `xelatex` is not already on `PATH`, `compile.sh` also checks these local TeX Live locations:

```bash
$HOME/texlive2026/bin/x86_64-linux
$HOME/.TinyTeX/bin/x86_64-linux
```

## Files

- `agentjet_tech_report.tex`: main paper source
- `sec/`: section files included by the main source
- `references.bib`: BibTeX bibliography
- `colm2025_conference.sty` and `colm2025_conference.bst`: conference style files
- `fig/`, `fig_group_2/`, `fig_group_3/`, `figs/`: figure assets
- `compile.sh`: reproducible XeLaTeX build script
- `latexmkrc`: optional latexmk configuration

## Generated Output

The local build produces:

```bash
agentjet_tech_report.pdf
```

Generated LaTeX auxiliary files and the main PDF are ignored by Git. Figure PDFs under the figure directories remain trackable.

## Verification

The current source was tested with XeTeX from TeX Live 2026:

```bash
./compile.sh
```

The test completed successfully and produced a 27-page `agentjet_tech_report.pdf`. The final log has no hard LaTeX errors, unresolved references, unresolved citations, or rerun requests. Remaining messages are layout/font warnings such as underfull boxes and font shape substitutions.

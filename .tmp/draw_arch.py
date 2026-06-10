#!/usr/bin/env python3
"""Draw the agentjet-latex project structure diagram using matplotlib.

Produces .imac/generated_figures/arch.jpg.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path("/home/fuqingxu/cc-workspace/agentjet_latex/.imac/generated_figures/arch.jpg")
OUT.parent.mkdir(parents=True, exist_ok=True)

# ---------- palette ----------
BG = "#F4F6FA"
INK = "#0F2A44"
MUTED = "#52607A"
C_BLD = "#1F6FEB"  # blue - build
C_TEX = "#E67E22"  # orange - main .tex
C_SEC = "#0E9F6E"  # green - sections
C_FIG = "#D6336C"  # pink - figures
C_CASE = "#7C3AED"  # violet - case studies
C_STY = "#52607A"  # slate - styles/bib

# ---------- box renderer ----------
def box(ax, x, y, w, h, text, fc, ec=None, fontsize=9, fontweight="bold", textcolor="white"):
    ec = ec or fc
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.3, edgecolor=ec, facecolor=fc, alpha=0.95,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=fontweight, color=textcolor, wrap=True)


def band(ax, x, y, w, h, label, fc, ec=None, fontsize=10):
    ec = ec or fc
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        linewidth=0, facecolor=fc, alpha=0.18,
    )
    ax.add_patch(patch)
    ax.text(x + 0.18, y + h - 0.32, label, ha="left", va="top",
            fontsize=fontsize, fontweight="bold", color=fc)


def arrow(ax, p1, p2, color="#94A3B8", lw=1.6, style="-|>", connectionstyle="arc3,rad=0.0"):
    arr = FancyArrowPatch(p1, p2, arrowstyle=style, color=color,
                          linewidth=lw, mutation_scale=14,
                          connectionstyle=connectionstyle)
    ax.add_patch(arr)


# ---------- canvas ----------
fig, ax = plt.subplots(figsize=(20, 11.25), dpi=120)
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.set_xlim(0, 20)
ax.set_ylim(0, 11.25)
ax.set_aspect("equal")
ax.axis("off")

# title
ax.text(10.0, 10.85, "agentjet-latex  —  Project Architecture (COLM 2025 tech report)",
        ha="center", va="center", fontsize=18, fontweight="bold", color=INK)
ax.text(10.0, 10.45,
        "LaTeX source repository of the AgentJet swarm RL training framework paper",
        ha="center", va="center", fontsize=10.5, color=MUTED, style="italic")

# ---------- Layer 1: Build pipeline ----------
band(ax, 0.4, 9.2, 19.2, 0.95, "Layer 1 — Build pipeline", C_BLD)
box(ax, 7.0, 9.32, 6.0, 0.65, "compile.sh   (xelatex + bibtex + xelatex)",
    fc=C_BLD, fontsize=11)
box(ax, 14.6, 9.32, 4.6, 0.65, "agentjet_tech_report.pdf", fc="#0B4FB0", fontsize=11)

# ---------- Layer 2: Main entry ----------
band(ax, 0.4, 8.05, 19.2, 0.95, "Layer 2 — Main entry", C_TEX)
box(ax, 6.5, 8.17, 7.0, 0.65,
    "agentjet_tech_report.tex  (documentclass article, COLM 2025 style)",
    fc=C_TEX, fontsize=11)

# ---------- Layer 3: Sections ----------
band(ax, 0.4, 4.5, 19.2, 3.35, "Layer 3 — Paper body  (sec/)", C_SEC)
sec_w, sec_h, gap = 2.55, 1.05, 0.18
sec_y_top, sec_y_bot = 6.85, 4.78
labels_top = [
    "sec_intro.tex\nIntroduction",
    "sec_related.tex\nRelated Work",
    "sec_agentjet.tex\nSwarm Architecture",
    "sec_capabilities.tex\nCapabilities",
    "sec_experiments.tex\nExperiments",
    "sec_auto_research.tex\nAuto Research + A3R\n+ Vibe Training",
    "sec_conclusion.tex\nConclusion",
]
labels_bot = [
    "sec_swarm.tex",
    "sec_swarm_training.tex",
    "sec_timeline.tex",
    "sec_vibe_rl.tex",
    "sec_implementation.tex",
    "sec_appendix.tex",
    "sec_experiments_*.tex\n(shared / nonshared /\n cocktail / multiturn)",
]
total_w = len(labels_top) * sec_w + (len(labels_top) - 1) * gap
x0 = (20 - total_w) / 2
for i, label in enumerate(labels_top):
    box(ax, x0 + i * (sec_w + gap), sec_y_top, sec_w, sec_h, label, fc=C_SEC, fontsize=8.4)
for i, label in enumerate(labels_bot):
    box(ax, x0 + i * (sec_w + gap), sec_y_bot, sec_w, 1.15, label,
        fc="#0B7A55", fontsize=7.8)

# ---------- Layer 3.5: Styles & bibliography (full-width thin band) ----------
band(ax, 0.4, 3.9, 19.2, 0.45, "Layer 6 — Styles & bibliography  (colm2025_conference.sty · neurips_2023.sty · fancyhdr.sty · natbib.sty · math_commands.tex · references.bib · sec/ref.bib)", C_STY, fontsize=9)

# ---------- Layer 4: Figures and data ----------
band(ax, 0.4, 2.4, 19.2, 1.45, "Layer 4 — Figures and data", C_FIG)
fig_w, fig_h, fig_gap = 4.55, 1.15, 0.20
fig_y = 2.55
fig_groups = [
    ("fig/   (40+ figures + 10 plot_*.py + CSVs)\narchitecture, system, fault-tolerance, debugging,\ncocktail vs separate, framework ablation, KL, werewolf, timeline, spy-game"),
    ("fig_group_2/   (cropped PDFs)\nswarm_academic_paper · swarm_coordinated_rl\ntoken & text-level timeline merge"),
    ("fig_group_3/   (overwatch screenshots)\noverwatch_offline.png · overwatch_rolling.png\n+ case-study images"),
    ("figs/   (brand logos)\nlogo · github-logo · hf-logo · modelscope-logo"),
]
total_fig_w = len(fig_groups) * fig_w + (len(fig_groups) - 1) * fig_gap
xf0 = (20 - total_fig_w) / 2
for i, label in enumerate(fig_groups):
    box(ax, xf0 + i * (fig_w + fig_gap), fig_y, fig_w, fig_h, label,
        fc=C_FIG, fontsize=7.8)

# ---------- Layer 5: Case studies ----------
band(ax, 0.4, 0.3, 19.2, 1.85, "Layer 5 — Case studies and sub-projects", C_CASE)
cs_w, cs_h, cs_gap = 6.25, 1.40, 0.20
cs_y = 0.50
case_studies = [
    "aime_exp/\nAIME 2023 case study\nsec_aime_exp.tex · aime_results_table.tex\nplot_aime.py · aime_eval.csv · aime_summary.csv\nfig_aime_pass1 / avg / pass2.png",
    "auto_research_kl/\nKL-loss ablation (A3R)\nmain_research_agent/ (plan, progress, final_report)\nexp_stage_1/{blueprints, results}\nexp_stage_2/{blueprints, results}\nplot_kl_loss_type_comparison.py",
    "agentjet_sourcecode_and_docs/\npointer to upstream AgentJet repo\n(full framework code & docs live on GitHub)",
]
total_cs_w = len(case_studies) * cs_w + (len(case_studies) - 1) * cs_gap
xc0 = (20 - total_cs_w) / 2
for i, label in enumerate(case_studies):
    box(ax, xc0 + i * (cs_w + cs_gap), cs_y, cs_w, cs_h, label,
        fc=C_CASE, fontsize=8.0)

# ---------- arrows between layers ----------
arrow(ax, (10.0, 9.32), (10.0, 8.83), color=C_BLD, lw=1.5)
arrow(ax, (17.0, 9.32), (17.0, 8.83), color="#0B4FB0", lw=1.2, style="->")
arrow(ax, (10.0, 8.17), (10.0, 6.95), color=C_TEX, lw=1.5)
arrow(ax, (10.0, 4.78), (10.0, 4.30), color=C_SEC, lw=1.5)
# upward return arrow from styles to main .tex
arrow(ax, (10.0, 3.95), (8.0, 8.10), color=C_STY, lw=1.2,
      connectionstyle="arc3,rad=0.18")
arrow(ax, (10.0, 2.55), (10.0, 2.10), color=C_FIG, lw=1.5)
# upward arrow from case studies to figures
arrow(ax, (10.0, 0.30), (10.0, 2.40), color=C_CASE, lw=1.3,
      connectionstyle="arc3,rad=0.05")

# ---------- legend (placed below the subtitle, full width) ----------
leg_items = [
    (C_BLD, "build"),
    (C_TEX, "main .tex"),
    (C_SEC, "section .tex"),
    (C_FIG, "figure / data"),
    (C_CASE, "case study"),
    (C_STY, "style / .bib"),
]
leg_x0 = 6.2
leg_y0 = 10.20
ax.text(leg_x0 - 0.95, leg_y0, "Legend:", fontsize=9.0, color=INK, fontweight="bold", va="center")
for i, (c, t) in enumerate(leg_items):
    x = leg_x0 + i * 1.85
    box(ax, x, leg_y0 - 0.10, 0.22, 0.18, "", fc=c, fontsize=0)
    ax.text(x + 0.28, leg_y0, t, fontsize=8.2, color=INK, va="center")

# ---------- save ----------
fig.tight_layout(pad=0.4)
fig.savefig(OUT, dpi=140, format="jpg", facecolor=fig.get_facecolor(), bbox_inches="tight")
print(f"Wrote {OUT}  ({os.path.getsize(OUT)} bytes)")

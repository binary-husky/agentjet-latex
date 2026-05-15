"""Cocktail vs separate training reward (v2), AIME (left) and AppWorld (right).

Reads fig/cocktail_vs_separate_v2.csv (produced by
fetch_cocktail_vs_separate_v2.py) and draws a 2-panel comparison of jointly
trained ("Cocktail") vs single-task ("Separate") per-step training reward.
Thin lines/markers show raw step rewards; thick lines show a 5-step rolling
average. Also prints the last-20-step mean reward and the per-task gap.
"""
import math
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
import seaborn as sns

HERE = Path(__file__).parent
CSV = HERE / "cocktail_vs_separate_v2.csv"
OUT = HERE / "cocktail_vs_separate_v2.pdf"

ROLL = 5          # 5-step rolling average (matches the caption)
TAIL = 20         # window for the reported end-of-training mean

PANELS = ["AIME", "AppWorld"]
REGIMES = ["Cocktail", "Separate"]

df = pd.read_csv(CSV)

# The AppWorld separate run is the shortest; clip every series to the
# common step range so all curves end at the same x and the per-task
# comparison spans the same number of optimizer steps.
STEP_MAX = int(df.groupby(["task", "regime"])["step"].max().min())
df = df[df["step"] <= STEP_MAX].copy()
print(f"clipped all series to steps 1..{STEP_MAX}")

# ---- end-of-training summary -------------------------------------------
print(f"mean reward over the last {TAIL} steps")
for task in PANELS:
    vals = {}
    for regime in REGIMES:
        d = df[(df["task"] == task) & (df["regime"] == regime)].sort_values("step")
        vals[regime] = d["mean_reward"].tail(TAIL).mean()
    gap = vals["Separate"] - vals["Cocktail"]
    print(
        f"  {task:8s}  cocktail={vals['Cocktail']:.3f}  "
        f"separate={vals['Separate']:.3f}  separate-cocktail={gap:+.3f}"
    )

# ---- plot ---------------------------------------------------------------
sns.set_theme(
    context="paper",
    style="ticks",
    font="DejaVu Sans",
    rc={
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.35,
        "legend.frameon": False,
    },
)

# The cocktail run is a single experiment (one server, both clients), so it
# keeps one color across both panels. The two separate runs are two distinct
# dedicated-model experiments, so each gets its own color.
COCKTAIL_LABEL = (
    "cocktail (1 server with Qwen3-8B, 2 clients running AppWorld "
    "and math agents respectively, batch size 16+16)"
)
# Colors from the seaborn "muted" palette, with cocktail moved to orange.
STYLE = {
    ("Cocktail", "AIME"): ("#ee854a", COCKTAIL_LABEL),     # muted orange
    ("Cocktail", "AppWorld"): ("#ee854a", COCKTAIL_LABEL),
    ("Separate", "AppWorld"): (
        "#4878d0",  # muted blue
        "separate AppWorld (1 dedicated Qwen3-8B, AppWorld only, batch size 32)",
    ),
    ("Separate", "AIME"): (
        "#6acc64",  # muted green
        "separate AIME (1 dedicated Qwen3-8B, AIME only, batch size 32)",
    ),
}


def ylim_for(task):
    """Per-panel limits padded around the raw rewards (AIME and AppWorld
    live on very different reward ranges, so a fixed 0..1 axis wastes space)."""
    v = df[df["task"] == task]["mean_reward"]
    lo = max(0.0, math.floor((v.min() - 0.03) / 0.05) * 0.05)
    hi = min(1.0, math.ceil((v.max() + 0.03) / 0.05) * 0.05)
    return lo, hi

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3), constrained_layout=True)

for ax, task in zip(axes, PANELS):
    sub = df[df["task"] == task]
    xmax = 0
    for regime in REGIMES:
        d = sub[sub["regime"] == regime].sort_values("step")
        if d.empty:
            continue
        c, lbl = STYLE[(regime, task)]
        # Draw the cocktail series on top so its curve is never hidden
        # behind a separate run where they overlap.
        z = 10 if regime == "Cocktail" else 0
        smooth = d["mean_reward"].rolling(ROLL, min_periods=1).mean()
        ax.plot(d["step"], d["mean_reward"], color=c, alpha=0.18,
                linewidth=0.9, zorder=z + 1)
        ax.scatter(d["step"], d["mean_reward"], color=c, alpha=0.28,
                   s=7, linewidths=0, zorder=z + 2)
        ax.plot(d["step"], smooth, color=c, linewidth=2.0, zorder=z + 3,
                label=lbl)
        xmax = max(xmax, int(d["step"].max()))
    ax.set_title(task)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Mean training reward")
    ax.set_xlim(0.5, xmax + 0.5)
    ax.set_ylim(*ylim_for(task))
    ax.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.2f"))
    ax.grid(True, axis="y", linestyle="--")
    ax.grid(False, axis="x")

# Collect handles from both panels and dedupe by label (cocktail appears in
# both panels but is one experiment, so it gets a single legend entry).
seen = {}
for ax in axes:
    for h, l in zip(*ax.get_legend_handles_labels()):
        seen.setdefault(l, h)
handles, labels = list(seen.values()), list(seen.keys())
fig.legend(
    handles, labels,
    loc="upper center", ncol=1,
    bbox_to_anchor=(0.5, -0.02),
    fontsize=8.5,
    handlelength=1.6, handletextpad=0.6, labelspacing=0.4,
    bbox_transform=fig.transFigure,
)

fig.savefig(OUT, bbox_inches="tight")
fig.savefig(OUT.with_suffix(".png"), dpi=220, bbox_inches="tight")
print(f"wrote {OUT}")

"""Cocktail vs separate (v3): training reward (top) and held-out eval (bottom).

A 2x2 grid. Columns are tasks (AIME left, AppWorld right). The top row is
the per-step training reward (same data and styling as v2). The bottom row
is the periodic held-out eval, plotting task_pass_rate@1 (solid) and
task_pass_rate@4 (dashed). The AIME eval panel shows both eval sets
(AIME-2026 = circles, DAPO-Math-Tiny-Val = squares); AppWorld has the
single appworld/dev set.

Reads:
    fig/cocktail_vs_separate_v2.csv        (training, from fetch_..._v2.py)
    fig/cocktail_vs_separate_v3_eval.csv   (eval, from fetch_..._v3_eval.py)
Writes:
    fig/cocktail_vs_separate_v3.pdf / .png

Run colors are kept identical to v2: the cocktail run is one experiment
(one server, two clients) so it keeps a single color across every panel;
the two separate runs are distinct dedicated-model experiments and each
keeps its own color.
"""
import math
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
import seaborn as sns

HERE = Path(__file__).parent
CSV_TRAIN = HERE / "cocktail_vs_separate_v2.csv"
CSV_EVAL = HERE / "cocktail_vs_separate_v3_eval.csv"
OUT = HERE / "cocktail_vs_separate_v3.pdf"

ROLL = 5          # 5-step rolling average on the training curves (as v2)
TAIL = 20         # window for the reported end-of-training/eval summary

PANELS = ["AIME", "AppWorld"]
REGIMES = ["Cocktail", "Separate"]

train = pd.read_csv(CSV_TRAIN)
ev = pd.read_csv(CSV_EVAL)

# Keep only the headline held-out sets: AIME-2026 for math, appworld/dev
# for AppWorld. (DAPO-Math-Tiny-Val is dropped per request.)
ev = ev[ev["dataset"] != "aime/DAPO-Math-Tiny-Val"].copy()

# Clip every series (training *and* eval) to the common step range so all
# four panels share an aligned x-axis and the comparison spans the same
# number of optimizer steps. The shortest series is the separate-AppWorld
# eval, which stops first.
train_max = train.groupby(["task", "regime"])["step"].max().min()
eval_max = ev.groupby(["task", "regime"])["step"].max().min()
STEP_MAX = int(min(train_max, eval_max))
train = train[train["step"] <= STEP_MAX].copy()
ev = ev[ev["step"] <= STEP_MAX].copy()
print(f"clipped all series to steps 0..{STEP_MAX}")

# ---- end-of-training / end-of-eval summary -----------------------------
print(f"\nmean training reward over the last {TAIL} steps")
for task in PANELS:
    vals = {}
    for regime in REGIMES:
        d = train[(train["task"] == task) & (train["regime"] == regime)]
        vals[regime] = d.sort_values("step")["mean_reward"].tail(TAIL).mean()
    gap = vals["Separate"] - vals["Cocktail"]
    print(
        f"  {task:8s}  cocktail={vals['Cocktail']:.3f}  "
        f"separate={vals['Separate']:.3f}  separate-cocktail={gap:+.3f}"
    )

print("\nfinal eval (last logged step) task_pass_rate@1 / @4")
for task in PANELS:
    for regime in REGIMES:
        d = ev[(ev["task"] == task) & (ev["regime"] == regime)]
        for dataset, g in d.groupby("dataset"):
            g = g.sort_values("step")
            last = g.iloc[-1]
            print(
                f"  {task:8s} {regime:8s} {dataset:24s} "
                f"step={int(last['step']):3d}  "
                f"pass@1={last['pass1']:5.2f}%  pass@4={last['pass4']:5.2f}%"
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

COCKTAIL_LABEL = (
    "cocktail (1 server with Qwen3-8B, 2 clients running AppWorld "
    "and math agents respectively, batch size 16+16)"
)
# Colors from the seaborn "muted" palette, cocktail moved to orange
# (identical to plot_cocktail_vs_separate_v2.py).
COLOR = {
    ("Cocktail", "AIME"): "#ee854a",       # muted orange
    ("Cocktail", "AppWorld"): "#ee854a",
    ("Separate", "AppWorld"): "#4878d0",   # muted blue
    ("Separate", "AIME"): "#6acc64",       # muted green
}
RUN_LABEL = {
    "Cocktail": COCKTAIL_LABEL,
    ("Separate", "AppWorld"): (
        "separate AppWorld (1 dedicated Qwen3-8B, AppWorld only, batch size 32)"
    ),
    ("Separate", "AIME"): (
        "separate AIME (1 dedicated Qwen3-8B, AIME only, batch size 32)"
    ),
}

# One marker per (single) held-out set; eval points are circles.
DATASET_MARKER = {
    "aime/AIME-2026": "o",
    "appworld/dev": "o",
}
# pass@1 solid, pass@4 dashed.
METRIC_STYLE = {"pass1": ("-", "pass@1"), "pass4": ((0, (5, 2)), "pass@4")}


def pad_ylim(values, lo_floor=0.0, hi_cap=None, q=0.05):
    lo = math.floor((values.min() - q * 0.6) / q) * q
    hi = math.ceil((values.max() + q * 0.6) / q) * q
    lo = max(lo_floor, lo)
    if hi_cap is not None:
        hi = min(hi_cap, hi)
    return lo, hi


# AIME is trained on dapo-math and evaluated on the held-out AIME-2026 set,
# so its panel titles name the dataset explicitly.
TRAIN_TITLE = {
    "AIME": "AIME (training reward on dapo-math)",
    "AppWorld": "AppWorld (training reward)",
}
EVAL_TITLE = {
    "AIME": "AIME (evaluating on AIME-2026)",
    "AppWorld": "AppWorld (evaluation success rate)",
}


fig, axes = plt.subplots(
    2, 2, figsize=(9.5, 6.2), constrained_layout=True, sharex="col"
)

# ---- top row: training reward (mirrors v2) ------------------------------
for ax, task in zip(axes[0], PANELS):
    sub = train[train["task"] == task]
    for regime in REGIMES:
        d = sub[sub["regime"] == regime].sort_values("step")
        if d.empty:
            continue
        c = COLOR[(regime, task)]
        z = 10 if regime == "Cocktail" else 0      # cocktail on top
        smooth = d["mean_reward"].rolling(ROLL, min_periods=1).mean()
        ax.plot(d["step"], d["mean_reward"], color=c, alpha=0.18,
                linewidth=0.9, zorder=z + 1)
        ax.scatter(d["step"], d["mean_reward"], color=c, alpha=0.28,
                   s=7, linewidths=0, zorder=z + 2)
        ax.plot(d["step"], smooth, color=c, linewidth=2.0, zorder=z + 3)
    ax.set_title(TRAIN_TITLE[task])
    ax.set_ylabel("Mean training reward")
    ax.set_ylim(*pad_ylim(sub["mean_reward"], hi_cap=1.0))
    ax.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.2f"))
    ax.tick_params(axis="x", labelbottom=False)   # x is shared with the eval row
    ax.grid(True, axis="y", linestyle="--")
    ax.grid(False, axis="x")

# ---- bottom row: held-out eval, pass@1 (solid) + pass@4 (dashed) --------
for ax, task in zip(axes[1], PANELS):
    sub = ev[ev["task"] == task]
    yvals = []
    for regime in REGIMES:
        d = sub[sub["regime"] == regime]
        if d.empty:
            continue
        c = COLOR[(regime, task)]
        z = 10 if regime == "Cocktail" else 0
        for dataset, g in d.groupby("dataset"):
            g = g.sort_values("step")
            mk = DATASET_MARKER.get(dataset, "o")
            for metric, (ls, _) in METRIC_STYLE.items():
                ax.plot(
                    g["step"], g[metric], color=c, linestyle=ls,
                    linewidth=1.7, alpha=0.9, marker=mk, markersize=3.8,
                    markeredgewidth=0, zorder=z + 2,
                )
                yvals.append(g[metric])
    ax.set_title(EVAL_TITLE[task])
    ax.set_xlabel("Training step")
    ax.set_ylabel("Eval task pass rate (%)")
    allv = pd.concat(yvals)
    ax.set_ylim(*pad_ylim(allv, lo_floor=0.0, hi_cap=100.0, q=5))
    ax.yaxis.set_major_formatter(mtick.FormatStrFormatter("%d"))
    ax.set_xlim(-STEP_MAX * 0.02, STEP_MAX * 1.02)
    ax.grid(True, axis="y", linestyle="--")
    ax.grid(False, axis="x")

# ---- per-panel style legends on the eval row ---------------------------
def style_handle(linestyle, marker=None):
    return mlines.Line2D(
        [], [], color="0.25", linestyle=linestyle, linewidth=1.7,
        marker=marker, markersize=4.5, markeredgewidth=0,
    )

# Both eval panels now show a single held-out set (AIME-2026 /
# appworld/dev), so the only style to explain is the metric line style.
for ax in (axes[1, 0], axes[1, 1]):
    leg = ax.legend(
        [style_handle(METRIC_STYLE["pass1"][0]),
         style_handle(METRIC_STYLE["pass4"][0])],
        ["pass@1 (solid)", "pass@4 (dashed)"],
        loc="lower right", fontsize=7.5, handlelength=2.0,
        handletextpad=0.5, labelspacing=0.3, frameon=True, framealpha=0.85,
    )
    leg.get_frame().set_edgecolor("none")
    leg.get_frame().set_facecolor("white")

# ---- shared figure legend: what the colors mean ------------------------
run_handles = [
    mlines.Line2D([], [], color=COLOR[("Cocktail", "AIME")], linewidth=2.4),
    mlines.Line2D([], [], color=COLOR[("Separate", "AIME")], linewidth=2.4),
    mlines.Line2D([], [], color=COLOR[("Separate", "AppWorld")], linewidth=2.4),
]
run_labels = [
    RUN_LABEL["Cocktail"],
    RUN_LABEL[("Separate", "AIME")],
    RUN_LABEL[("Separate", "AppWorld")],
]
fig.legend(
    run_handles, run_labels,
    loc="upper center", ncol=1,
    bbox_to_anchor=(0.5, -0.01),
    fontsize=8.5,
    handlelength=1.6, handletextpad=0.6, labelspacing=0.4,
    bbox_transform=fig.transFigure,
)

fig.savefig(OUT, bbox_inches="tight")
fig.savefig(OUT.with_suffix(".png"), dpi=220, bbox_inches="tight")
print(f"\nwrote {OUT}")

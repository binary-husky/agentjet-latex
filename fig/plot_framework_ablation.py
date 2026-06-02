"""Framework-agnostic training: 4-arm ablation under one identical recipe.

Reads two CSVs produced by ``fetch_framework_ablation.py``:
- ``fig/framework_ablation_train.csv``  per-step training reward
- ``fig/framework_ablation_eval.csv``   per-checkpoint held-out eval reward
  (one row per dataset)

Draws a 2-panel comparison of the four agent-loop frameworks
(OpenAI SDK, LangChain, AgentScope, Raw HTTP), each trained under the same
Qwen3-8B GRPO recipe on DAPO-Math-17k. The left panel is the per-step
training reward (thin raw + thick rolling-mean overlay); the right panel
is the held-out eval reward averaged across AIME-2025, AIME-2026, and
DAPO-Math-Tiny-Val (markers at each checkpoint). The plot prints the
final-checkpoint cross-arm spread.
"""
import math
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
import seaborn as sns

HERE = Path(__file__).parent
CSV_TRAIN = HERE / "framework_ablation_train.csv"
CSV_EVAL = HERE / "framework_ablation_eval.csv"
OUT = HERE / "fig_framework_ablation.pdf"

ROLL = 5          # 5-step rolling average on the training curves
TAIL = 10         # window for the reported end-of-training mean

ARMS = ["openai", "langchain", "agentscope", "rawhttp"]
LABEL = {
    "openai":     "OpenAI SDK",
    "langchain":  "LangChain",
    "agentscope": "AgentScope",
    "rawhttp":    "Raw HTTP",
}
# seaborn "muted" palette; same swatches used elsewhere in the paper.
COLOR = {
    "openai":     "#4878d0",  # muted blue
    "langchain":  "#6acc64",  # muted green
    "agentscope": "#ee854a",  # muted orange
    "rawhttp":    "#956cb4",  # muted purple
}

train = pd.read_csv(CSV_TRAIN)
ev = pd.read_csv(CSV_EVAL)

# Clip to the common step range so every arm spans the same x-axis.
TRAIN_MAX = int(train.groupby("framework")["step"].max().min())
EVAL_MAX = int(ev.groupby("framework")["step"].max().min())
train = train[train["step"] <= TRAIN_MAX].copy()
ev = ev[ev["step"] <= EVAL_MAX].copy()

# Eval curve = mean across the three held-out datasets per (arm, step).
eval_mean = (
    ev.groupby(["framework", "step"], as_index=False)["mean_reward"].mean()
)

# ---- end-of-training / final-checkpoint summary -----------------------------
print(f"clipped to train steps 1..{TRAIN_MAX}, eval steps 0..{EVAL_MAX}")
print(f"\nmean training reward over the last {TAIL} steps")
for arm in ARMS:
    d = train[train["framework"] == arm].sort_values("step")
    print(f"  {LABEL[arm]:11s} {d['mean_reward'].tail(TAIL).mean():.3f}")

print(f"\nfinal-checkpoint eval reward (step {EVAL_MAX}, average of AIME-2025, AIME-2026 and DAPO-Math-Tiny-Val)")
finals = {}
for arm in ARMS:
    d = eval_mean[(eval_mean["framework"] == arm) & (eval_mean["step"] == EVAL_MAX)]
    if not d.empty:
        finals[arm] = float(d["mean_reward"].iloc[0])
        print(f"  {LABEL[arm]:11s} {finals[arm]:.3f}")
SPREAD = max(finals.values()) - min(finals.values())
print(f"final-step cross-arm spread = {SPREAD:.3f}")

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


def pad_ylim(values, q=0.05, lo_floor=None, hi_cap=None):
    lo = math.floor((values.min() - q * 0.6) / q) * q
    hi = math.ceil((values.max() + q * 0.6) / q) * q
    if lo_floor is not None:
        lo = max(lo_floor, lo)
    if hi_cap is not None:
        hi = min(hi_cap, hi)
    return lo, hi


fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.3), constrained_layout=True)

# ---- left panel: per-step training reward ------------------------------
ax = axes[0]
for arm in ARMS:
    d = train[train["framework"] == arm].sort_values("step")
    if d.empty:
        continue
    c = COLOR[arm]
    smooth = d["mean_reward"].rolling(ROLL, min_periods=1).mean()
    ax.plot(d["step"], d["mean_reward"], color=c, alpha=0.20, linewidth=0.9, zorder=1)
    ax.scatter(d["step"], d["mean_reward"], color=c, alpha=0.28, s=7,
               linewidths=0, zorder=2)
    ax.plot(d["step"], smooth, color=c, linewidth=2.0, zorder=3)
ax.set_title("Training reward (DAPO-Math-17k)")
ax.set_xlabel("Training step")
ax.set_ylabel("Mean training reward")
ax.set_ylim(*pad_ylim(train["mean_reward"], q=0.05, lo_floor=0.0, hi_cap=1.0))
ax.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.2f"))
ax.set_xlim(-TRAIN_MAX * 0.02, TRAIN_MAX * 1.02)
ax.grid(True, axis="y", linestyle="--")
ax.grid(False, axis="x")

# ---- right panel: per-checkpoint eval reward ---------------------------
ax = axes[1]
for arm in ARMS:
    d = eval_mean[eval_mean["framework"] == arm].sort_values("step")
    if d.empty:
        continue
    c = COLOR[arm]
    ax.plot(d["step"], d["mean_reward"], color=c, linewidth=1.8, marker="o",
            markersize=4.5, markeredgewidth=0, alpha=0.95, zorder=3)
ax.set_title("Held-out eval reward\n(average of AIME-2025, AIME-2026 and DAPO-Math-Tiny-Val)")
ax.set_xlabel("Training step")
ax.set_ylabel("Eval mean reward")
ax.set_ylim(*pad_ylim(eval_mean["mean_reward"], q=0.05, lo_floor=0.0, hi_cap=1.0))
ax.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.2f"))
ax.set_xlim(-EVAL_MAX * 0.04, EVAL_MAX * 1.04)
ax.grid(True, axis="y", linestyle="--")
ax.grid(False, axis="x")

# Annotate the final-step spread on the eval panel.
ax.annotate(
    f"spread = {SPREAD:.3f}",
    xy=(0.97, 0.05), xycoords="axes fraction", ha="right", va="bottom",
    fontsize=9, fontweight="bold", color="0.25",
)

# ---- shared figure legend ----------------------------------------------
handles = [
    mlines.Line2D([], [], color=COLOR[arm], linewidth=2.2, marker="o",
                  markersize=4.5, markeredgewidth=0)
    for arm in ARMS
]
labels = [LABEL[arm] for arm in ARMS]
fig.legend(
    handles, labels,
    loc="upper center", ncol=4,
    bbox_to_anchor=(0.5, -0.02),
    fontsize=9,
    handlelength=1.6, handletextpad=0.6, columnspacing=1.6,
    bbox_transform=fig.transFigure,
)

fig.savefig(OUT, bbox_inches="tight")
fig.savefig(OUT.with_suffix(".png"), dpi=220, bbox_inches="tight")
print(f"\nwrote {OUT}")

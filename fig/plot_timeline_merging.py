"""Timeline-merging ablation: reward, LLM-call count, and actor-update wall time.

Reads fig/timeline_merging_metrics.csv (produced by fetch_timeline_merging.py),
clips to the first 25 training steps, and draws a 3-panel comparison of the
runs with and without timeline merging. Also prints the wall-clock speedup
(mean per-step ratio of timing_s/update_actor).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
import seaborn as sns

HERE = Path(__file__).parent
CSV = HERE / "timeline_merging_metrics.csv"
OUT = HERE / "fig_timeline_merging.pdf"

STEP_MAX = 25  # user-requested window: steps 0..25

LABEL_OFF = "Without timeline merging"
LABEL_ON = "With timeline merging"

PANELS = [
    ("critic/real_reward", "Real reward"),
    ("critic/llm_call_cnt", "LLM calls per step"),
    ("timing_s/update_actor", "Actor-update wall time (s)"),
]

df = pd.read_csv(CSV)
df = df[df["step"] <= STEP_MAX].copy()

# ---- wall-clock speedup -------------------------------------------------
def per_step_mean(metric):
    sub = df[df["metric"] == metric]
    off = sub[sub["run"] == LABEL_OFF]["value"]
    on = sub[sub["run"] == LABEL_ON]["value"]
    return off.mean(), on.mean()

t_off, t_on = per_step_mean("timing_s/update_actor")
c_off, c_on = per_step_mean("critic/llm_call_cnt")
print(f"steps 1..{STEP_MAX}")
print(f"  timing_s/update_actor : off={t_off:.2f}s  on={t_on:.2f}s  "
      f"speedup = {t_off / t_on:.2f}x")
print(f"  critic/llm_call_cnt   : off={c_off:.1f}   on={c_on:.1f}    "
      f"reduction = {c_off / c_on:.2f}x")
SPEEDUP = t_off / t_on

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

COLORS = {
    LABEL_OFF: "#4878d0",  # muted blue   — baseline (no merging)
    LABEL_ON: "#ee854a",   # muted orange — timeline merging on
}
SMOOTH_SPAN = 4

fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.0), constrained_layout=True)

for ax, (metric, title) in zip(axes, PANELS):
    sub = df[df["metric"] == metric]
    for label in (LABEL_OFF, LABEL_ON):
        d = sub[sub["run"] == label].sort_values("step")
        if d.empty:
            continue
        c = COLORS[label]
        smooth = d["value"].ewm(span=SMOOTH_SPAN, adjust=False).mean()
        ax.plot(d["step"], d["value"], color=c, alpha=0.20, linewidth=0.9, zorder=1)
        ax.scatter(d["step"], d["value"], color=c, alpha=0.30, s=8, linewidths=0, zorder=2)
        ax.plot(d["step"], smooth, color=c, linewidth=2.0, zorder=3, label=label)
    ax.set_title(title)
    ax.set_xlabel("Training step")
    ax.set_ylabel("")
    ax.set_xlim(0.5, STEP_MAX + 0.5)
    ax.grid(True, axis="y", linestyle="--")
    ax.grid(False, axis="x")
    ax.margins(y=0.10)

axes[0].yaxis.set_major_formatter(mtick.FormatStrFormatter("%.2f"))

# annotate the speedup on the wall-time panel
axes[2].annotate(
    f"{SPEEDUP:.2f}x faster",
    xy=(0.96, 0.92), xycoords="axes fraction", ha="right", va="top",
    fontsize=10, fontweight="bold", color=COLORS[LABEL_ON],
)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles, labels,
    loc="upper center", ncol=2,
    bbox_to_anchor=(0.5, -0.02),
    fontsize=9,
    bbox_transform=fig.transFigure,
)

fig.savefig(OUT, bbox_inches="tight")
fig.savefig(OUT.with_suffix(".png"), dpi=220, bbox_inches="tight")
print(f"wrote {OUT}")

"""Compare no-intervention vs human-intervention vibe-training runs.

No-intervention run  (reward hacking via mutual description copying):
    SwanLab `binaryhusky/spy-game-rl`, run `zku3ujg2k3unvt61jbu0s`
    -> fig/spy_game_rl_metrics.csv

Human-intervention run (patched prompt penalising repetition):
    SwanLab `fuqingxu/spy-game-rl`, run `gl5lfbvzg8ngemery11k3`
    -> fig/spy_game_rl_metrics_patched.csv
"""
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
import seaborn as sns

HERE = Path(__file__).parent
CSV_NO_INT = HERE / "spy_game_rl_metrics.csv"
CSV_PATCH  = HERE / "spy_game_rl_metrics_patched.csv"
OUT = HERE / "fig_spy_game_rl_compare.pdf"

RENAME = {
    "critic/rewards/mean": "reward",
    "actor/entropy": "entropy",
}

def load(path, label):
    df = pd.read_csv(path).rename(columns=RENAME).sort_values("step").reset_index(drop=True)
    df["run"] = label
    return df[["step", "reward", "entropy", "run"]]

LABEL_NO_INT = "No human intervention"
LABEL_PATCH  = "Human-intervention patch"

df_no  = load(CSV_NO_INT, LABEL_NO_INT)
df_pat = load(CSV_PATCH,  LABEL_PATCH)

SMOOTH_SPAN = 5
for d in (df_no, df_pat):
    for col in ("reward", "entropy"):
        d[f"{col}_smooth"] = d[col].ewm(span=SMOOTH_SPAN, adjust=False).mean()

# Clip x-axis to the no-intervention run's range (matches the original
# fig_spy_game_rl_curves figure, which only ran ~39 GRPO steps).
XMAX = float(df_no["step"].max())
XMIN = float(df_no["step"].min())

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
    LABEL_NO_INT: "#4878d0",  # muted blue   — the buggy / hacked run
    LABEL_PATCH:  "#ee854a",  # muted orange — the patched run
}

panels = [
    ("reward",  "Mean reward"),
    ("entropy", "Policy entropy"),
]

fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), constrained_layout=True)

for ax, (col, title) in zip(axes, panels):
    for d, label in ((df_no, LABEL_NO_INT), (df_pat, LABEL_PATCH)):
        c = COLORS[label]
        d_clip = d[d["step"] <= XMAX]
        ax.plot(d_clip["step"], d_clip[col], color=c, alpha=0.20, linewidth=0.9, zorder=1)
        ax.scatter(d_clip["step"], d_clip[col], color=c, alpha=0.30, s=8, linewidths=0, zorder=2)
        ax.plot(d_clip["step"], d_clip[f"{col}_smooth"], color=c, linewidth=2.0, zorder=3, label=label)
    ax.set_title(title)
    ax.set_xlabel("Training step")
    ax.set_ylabel("")
    ax.set_xlim(XMIN - 0.5, XMAX + 0.5)
    ax.grid(True, axis="y", linestyle="--")
    ax.grid(False, axis="x")
    ax.margins(y=0.10)

axes[0].yaxis.set_major_formatter(mtick.FormatStrFormatter("%.2f"))
axes[1].yaxis.set_major_formatter(mtick.FormatStrFormatter("%.2f"))

# Single shared legend below the x-axis labels (well clear of "Training step").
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

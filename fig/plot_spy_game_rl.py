"""Plot reward / entropy / response_length curves for the Who-is-the-Spy RL run.

Data source: SwanLab project `binaryhusky/spy-game-rl`, run `zku3ujg2k3unvt61jbu0s`
(experiment name: agent_roll_7b_vs_qwen_max).
"""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
import seaborn as sns

HERE = Path(__file__).parent
CSV = HERE / "spy_game_rl_metrics.csv"
OUT = HERE / "fig_spy_game_rl_curves.pdf"

df = pd.read_csv(CSV).rename(columns={
    "critic/rewards/mean": "reward",
    "actor/entropy": "entropy",
    "response_length/mean": "response_length",
}).sort_values("step").reset_index(drop=True)

# Smoothed trend (centered EWMA) used as the foreground line.
SMOOTH_SPAN = 5
for col in ("reward", "entropy", "response_length"):
    df[f"{col}_smooth"] = df[col].ewm(span=SMOOTH_SPAN, adjust=False).mean()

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

# Muted, paper-friendly palette (deep blue / wine red / sage green).
COLORS = {
    "reward":          "#2E5A88",
    "entropy":         "#A23B3B",
    "response_length": "#3F7A5E",
}

fig, axes = plt.subplots(1, 3, figsize=(11.0, 2.9), constrained_layout=True)

panels = [
    ("reward",          "Mean reward",            "reward",            None),
    ("entropy",         "Policy entropy",         "entropy",           None),
    ("response_length", "Mean response length",   "tokens",            None),
]

for ax, (col, title, ylabel, _) in zip(axes, panels):
    color = COLORS[col]
    # Raw data: faint scatter + thin line so the noise is visible but not loud.
    ax.plot(
        df["step"], df[col],
        color=color, alpha=0.22, linewidth=0.9, zorder=1,
    )
    ax.scatter(
        df["step"], df[col],
        color=color, alpha=0.35, s=8, linewidths=0, zorder=2,
    )
    # Smoothed trend on top.
    ax.plot(
        df["step"], df[f"{col}_smooth"],
        color=color, linewidth=2.0, zorder=3,
    )
    ax.set_title(title)
    ax.set_xlabel("Training step")
    ax.set_ylabel(ylabel)
    ax.set_xlim(df["step"].min() - 0.5, df["step"].max() + 0.5)
    ax.grid(True, axis="y", linestyle="--")
    ax.grid(False, axis="x")
    ax.margins(y=0.10)

# Reward panel: format y-axis as fractions and annotate start/end.
ax_r = axes[0]
ax_r.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.2f"))
r_start = df["reward_smooth"].iloc[0]
r_end = df["reward_smooth"].iloc[-1]
ax_r.annotate(
    f"{r_end:.2f}",
    xy=(df["step"].iloc[-1], r_end),
    xytext=(-4, 6), textcoords="offset points",
    fontsize=8.5, color=COLORS["reward"], ha="right",
)
ax_r.annotate(
    f"{r_start:.2f}",
    xy=(df["step"].iloc[0], r_start),
    xytext=(4, -10), textcoords="offset points",
    fontsize=8.5, color=COLORS["reward"], ha="left",
)

axes[1].yaxis.set_major_formatter(mtick.FormatStrFormatter("%.2f"))
axes[2].yaxis.set_major_formatter(mtick.FormatStrFormatter("%.0f"))

fig.savefig(OUT, bbox_inches="tight")
fig.savefig(OUT.with_suffix(".png"), dpi=220, bbox_inches="tight")
print(f"wrote {OUT}")

"""Color-scheme variants of the cocktail-vs-separate (v2) figure.

Reads fig/cocktail_vs_separate_v2.csv and renders the same 2-panel plot
under several seaborn palettes so a final color scheme can be chosen.
For each palette it writes a standalone
fig/cocktail_vs_separate_v2_<palette>.{pdf,png}, and it also writes one
montage fig/cocktail_vs_separate_v2_palettes.png stacking every variant
(one palette per row) for side-by-side comparison.

Per-panel y-limits are derived from the data (AIME and AppWorld live on
very different reward ranges) instead of a fixed 0..1 axis.
"""
import math
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
import seaborn as sns

HERE = Path(__file__).parent
CSV = HERE / "cocktail_vs_separate_v2.csv"

ROLL = 5
PANELS = ["AIME", "AppWorld"]
REGIMES = ["Cocktail", "Separate"]

# series key -> (legend label).  Color is taken from the active palette.
COCKTAIL_LABEL = (
    "cocktail (1 server with Qwen3-8B, 2 clients running AppWorld "
    "and math agents respectively, batch size 16+16)"
)
LABELS = {
    ("Cocktail", "AIME"): COCKTAIL_LABEL,
    ("Cocktail", "AppWorld"): COCKTAIL_LABEL,
    ("Separate", "AppWorld"):
        "separate AppWorld (1 dedicated Qwen3-8B, AppWorld only, batch size 32)",
    ("Separate", "AIME"):
        "separate AIME (1 dedicated Qwen3-8B, AIME only, batch size 32)",
}

# Qualitative seaborn palettes worth comparing for 3 categorical lines.
PALETTES = {
    "deep": sns.color_palette("deep"),
    "colorblind": sns.color_palette("colorblind"),
    "muted": sns.color_palette("muted"),
    "set2": sns.color_palette("Set2"),
    "dark2": sns.color_palette("Dark2"),
    "husl": sns.color_palette("husl", 6),
}

df = pd.read_csv(CSV)
STEP_MAX = int(df.groupby(["task", "regime"])["step"].max().min())
df = df[df["step"] <= STEP_MAX].copy()


def ylim_for(task: str):
    """Nice per-panel limits padded around the raw rewards."""
    v = df[df["task"] == task]["mean_reward"]
    lo = max(0.0, math.floor((v.min() - 0.03) / 0.05) * 0.05)
    hi = min(1.0, math.ceil((v.max() + 0.03) / 0.05) * 0.05)
    return lo, hi


def color_map(palette):
    """Map the 3 series onto the first 3 palette colors.

    cocktail keeps one color across both panels; the two separate runs are
    distinct experiments and get their own colors.
    """
    return {
        ("Cocktail", "AIME"): palette[0],
        ("Cocktail", "AppWorld"): palette[0],
        ("Separate", "AppWorld"): palette[1],
        ("Separate", "AIME"): palette[2],
    }


def draw(axes, palette):
    cmap = color_map(palette)
    for ax, task in zip(axes, PANELS):
        sub = df[df["task"] == task]
        for regime in REGIMES:
            d = sub[sub["regime"] == regime].sort_values("step")
            if d.empty:
                continue
            c = cmap[(regime, task)]
            smooth = d["mean_reward"].rolling(ROLL, min_periods=1).mean()
            ax.plot(d["step"], d["mean_reward"], color=c, alpha=0.16,
                    linewidth=0.9, zorder=1)
            ax.scatter(d["step"], d["mean_reward"], color=c, alpha=0.26,
                       s=7, linewidths=0, zorder=2)
            ax.plot(d["step"], smooth, color=c, linewidth=2.0, zorder=3,
                    label=LABELS[(regime, task)])
        ax.set_title(task)
        ax.set_xlabel("Training step")
        ax.set_ylabel("Mean training reward")
        ax.set_xlim(0.5, STEP_MAX + 0.5)
        ax.set_ylim(*ylim_for(task))
        ax.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.2f"))
        ax.grid(True, axis="y", linestyle="--")
        ax.grid(False, axis="x")


def legend_on(fig, ref_axes, y):
    seen = {}
    for ax in ref_axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(
        list(seen.values()), list(seen.keys()),
        loc="upper center", ncol=1, bbox_to_anchor=(0.5, y),
        fontsize=8.5, handlelength=1.6, handletextpad=0.6,
        labelspacing=0.4, bbox_transform=fig.transFigure,
    )


RC = {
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
}
sns.set_theme(context="paper", style="ticks", font="DejaVu Sans", rc=RC)

# ---- standalone variant files ------------------------------------------
for name, pal in PALETTES.items():
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3), constrained_layout=True)
    draw(axes, pal)
    legend_on(fig, axes, -0.02)
    out = HERE / f"cocktail_vs_separate_v2_{name}.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out.name} (+.png)")

# ---- comparison montage -------------------------------------------------
n = len(PALETTES)
fig, axes = plt.subplots(n, 2, figsize=(9.5, 2.7 * n), constrained_layout=True)
for row, (name, pal) in zip(axes, PALETTES.items()):
    draw(row, pal)
    row[0].set_ylabel(f"{name}\nMean training reward", fontweight="bold")
montage = HERE / "cocktail_vs_separate_v2_palettes.png"
fig.savefig(montage, dpi=170, bbox_inches="tight")
plt.close(fig)
print(f"wrote {montage.name}  (compare all {n} palettes here)")

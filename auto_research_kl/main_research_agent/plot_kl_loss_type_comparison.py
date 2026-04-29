import ast
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

RESULTS_DIR = Path(__file__).resolve().parent.parent / "exp_stage_1" / "results"
OUT_PATH = Path(__file__).resolve().parent / "kl_loss_type_comparison.png"

KL_TYPES = {
    "kl_type_kl": "kl",
    "kl_type_abs": "abs",
    "kl_type_mse": "mse",
    "kl_type_low_var_kl": "low_var_kl",
}


def load_val(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(ast.literal_eval(line))
    return rows


records = []
for dir_name, label in KL_TYPES.items():
    for row in load_val(RESULTS_DIR / dir_name / "val.md"):
        records.append(
            {
                "kl_type": label,
                "step": row["global_steps"],
                "pass@1": row["task_pass_rate@1"],
                "pass@4": row["task_pass_rate@4"],
            }
        )

df = pd.DataFrame(records)
df_long = df.melt(
    id_vars=["kl_type", "step"],
    value_vars=["pass@1", "pass@4"],
    var_name="metric",
    value_name="score",
)

sns.set_theme(style="whitegrid", context="talk")
palette = sns.color_palette("Set2", n_colors=len(KL_TYPES))
hue_order = ["abs", "kl", "low_var_kl", "mse"]

g = sns.relplot(
    data=df_long,
    x="step",
    y="score",
    hue="kl_type",
    hue_order=hue_order,
    style="kl_type",
    style_order=hue_order,
    col="metric",
    kind="line",
    marker="o",
    markersize=10,
    linewidth=2.5,
    palette=palette,
    height=5,
    aspect=1.25,
    facet_kws={"sharey": False},
)

g.set_axis_labels("Training Step", "Pass Rate")
g.set_titles("{col_name}")
g.fig.suptitle(
    "KL Loss Type Comparison (Stage 1, kl_loss_coef=0.002)",
    fontsize=16,
    y=1.03,
)
for ax in g.axes.flat:
    ax.grid(True, alpha=0.3)

g._legend.set_title("KL Loss Type")
g.fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
print(f"Saved figure to {OUT_PATH}")

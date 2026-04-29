"""Generate seaborn figures for AIME swarm-RL experiments.

Three runs with identical recipe (GRPO, swarm RL, ppo_epochs=2, rollout_n=8,
val_pass_n=4, n_tasks=30/dataset, lr=1e-6) differing only in base model:
  Run A (032126) Qwen3-8B
  Run B (032135) Qwen3-14B
  Run C (032439) Qwen2.5-14B-Instruct
Datasets: AIME-2024, AIME-2025, AIME-2026 (30 problems each).
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(
    "/mnt/data_cpfs/qingxu.fu/alpha_auto_research/agentjet_codebase/saved_experiments"
)
OUT = Path("/mnt/data_cpfs/qingxu.fu/agentjet/search/latex/aime_exp")

RUNS = {
    "Qwen3-8B": ROOT / "aime_swarm_14b_v33_ppoepoch4_v3_20260427-032126" / "eval_results.log",
    "Qwen3-14B": ROOT / "aime_swarm_14b_v33_ppoepoch4_v3_20260427-032135" / "eval_results.log",
    "Qwen2.5-14B-Instruct": ROOT / "aime_swarm_14b_v33_ppoepoch4_v3_20260427-032439" / "eval_results.log",
}

LINE_RE = re.compile(
    r"\[EVAL @ step (\d+)\]\s+(AIME-\d+)\s+avg_reward=([\d.]+)\s+"
    r"pass@1=([\d.]+)%\s+pass@2=([\d.]+)%"
)


def parse(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.read_text().splitlines():
        m = LINE_RE.search(line)
        if not m:
            continue
        step, dataset, avg, p1, p2 = m.groups()
        rows.append(
            {
                "step": int(step),
                "dataset": dataset,
                "avg_reward": float(avg),
                "pass@1": float(p1),
                "pass@2": float(p2),
            }
        )
    return pd.DataFrame(rows)


frames = []
for name, path in RUNS.items():
    df = parse(path)
    df["model"] = name
    frames.append(df)
data = pd.concat(frames, ignore_index=True)
data.to_csv(OUT / "aime_eval.csv", index=False)
print(data.head())

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
palette = {
    "Qwen2.5-14B-Instruct": "#d62728",
    "Qwen3-8B": "#1f77b4",
    "Qwen3-14B": "#2ca02c",
}
markers = {
    "Qwen2.5-14B-Instruct": "X",
    "Qwen3-8B": "o",
    "Qwen3-14B": "s",
}

# ---------- Figure 1: pass@1 per dataset ----------
datasets = ["AIME-2024", "AIME-2025", "AIME-2026"]
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.7), sharey=True)
for ax, ds in zip(axes, datasets):
    sub = data[data["dataset"] == ds]
    sns.lineplot(
        data=sub,
        x="step",
        y="pass@1",
        hue="model",
        style="model",
        markers=markers,
        dashes=False,
        palette=palette,
        markersize=8,
        linewidth=2,
        ax=ax,
        legend=(ax is axes[-1]),
    )
    ax.set_title(ds)
    ax.set_xlabel("Training step")
    ax.set_ylim(0, 70)
ax.legend(title="Base model", loc="lower right", frameon=True)
axes[0].set_ylabel("pass@1 (\\%)" if False else "pass@1 (%)")
fig.tight_layout()
fig.savefig(OUT / "fig_aime_pass1.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig_aime_pass1.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------- Figure 2: pass@2 per dataset ----------
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.7), sharey=True)
for ax, ds in zip(axes, datasets):
    sub = data[data["dataset"] == ds]
    sns.lineplot(
        data=sub,
        x="step",
        y="pass@2",
        hue="model",
        style="model",
        markers=markers,
        dashes=False,
        palette=palette,
        markersize=8,
        linewidth=2,
        ax=ax,
        legend=(ax is axes[-1]),
    )
    ax.set_title(ds)
    ax.set_xlabel("Training step")
    ax.set_ylim(0, 80)
ax.legend(title="Base model", loc="lower right", frameon=True)
axes[0].set_ylabel("pass@2 (%)")
fig.tight_layout()
fig.savefig(OUT / "fig_aime_pass2.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig_aime_pass2.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------- Figure 3: averaged across the three AIME datasets ----------
agg = (
    data.groupby(["model", "step"], as_index=False)
    .agg(pass_at_1=("pass@1", "mean"), pass_at_2=("pass@2", "mean"))
)
fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.7))
for ax, metric, title in zip(
    axes,
    ["pass_at_1", "pass_at_2"],
    ["pass@1 (avg over AIME-2024/2025/2026)", "pass@2 (avg over AIME-2024/2025/2026)"],
):
    sns.lineplot(
        data=agg,
        x="step",
        y=metric,
        hue="model",
        style="model",
        markers=markers,
        dashes=False,
        palette=palette,
        markersize=8,
        linewidth=2,
        ax=ax,
        legend=(ax is axes[-1]),
    )
    ax.set_title(title)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Score (%)")
axes[-1].legend(title="Base model", loc="lower right", frameon=True)
fig.tight_layout()
fig.savefig(OUT / "fig_aime_avg.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig_aime_avg.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------- Numeric summary used in the LaTeX table ----------
summary_rows = []
for model, sub in data.groupby("model"):
    for ds in datasets:
        ds_sub = sub[sub["dataset"] == ds].sort_values("step")
        if ds_sub.empty:
            continue
        first = ds_sub.iloc[0]
        last = ds_sub.iloc[-1]
        best = ds_sub.loc[ds_sub["pass@1"].idxmax()]
        summary_rows.append(
            {
                "model": model,
                "dataset": ds,
                "step_init": int(first["step"]),
                "p1_init": first["pass@1"],
                "p2_init": first["pass@2"],
                "step_last": int(last["step"]),
                "p1_last": last["pass@1"],
                "p2_last": last["pass@2"],
                "step_best": int(best["step"]),
                "p1_best": best["pass@1"],
                "p2_best": best["pass@2"],
            }
        )
summary = pd.DataFrame(summary_rows)
summary.to_csv(OUT / "aime_summary.csv", index=False)
print(summary.to_string(index=False))

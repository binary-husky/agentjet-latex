"""Collect the cocktail-vs-separate (v3) periodic *eval* results.

Companion to fetch_cocktail_vs_separate_v2.py (which collects per-step
*training* reward). This script parses the held-out evaluation logs that
the same three runs emit every 10 optimizer steps:

    Cocktail (joint)   : cocktail_results_v2
        -> results_aime/eval_results_aime.log       (AIME-2026, DAPO-Math-Tiny-Val)
        -> results_appworld/eval_results_appworld.log (appworld/dev)

    Separate AIME      : cocktail_results_v2_r075
        -> results_aime/eval_results_aime.log

    Separate AppWorld  : cocktail_results_v2_r025
        -> results_appworld/eval_results_appworld.log

Each log line looks like:

    [EVAL @ step 30] aime/AIME-2026  mean_reward=0.4917  std_reward=0.4999 \
        task_pass_rate@1=49.17%  task_pass_rate@4=63.33%  n_tasks=30  n_rollouts=120

The source dir lives in the agentjet codebase (override with the
COCKTAIL_V2_ROOT env var). Output -> fig/cocktail_vs_separate_v3_eval.csv
(long format: step, task, regime, dataset, mean_reward, std_reward,
pass1, pass4, n_tasks, n_rollouts).
"""
import os
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
OUT = HERE / "cocktail_vs_separate_v3_eval.csv"

ROOT = Path(
    os.environ.get(
        "COCKTAIL_V2_ROOT",
        "/mnt/data_cpfs/qingxu.fu/alpha_auto_research/agentjet_codebase",
    )
)

# (task, regime) -> eval log file, relative to ROOT
SOURCES = {
    ("AIME", "Cocktail"): "cocktail_results_v2/results_aime/eval_results_aime.log",
    ("AppWorld", "Cocktail"): "cocktail_results_v2/results_appworld/eval_results_appworld.log",
    ("AIME", "Separate"): "cocktail_results_v2_r075/results_aime/eval_results_aime.log",
    ("AppWorld", "Separate"): "cocktail_results_v2_r025/results_appworld/eval_results_appworld.log",
}

LINE_RE = re.compile(
    r"\[EVAL @ step (?P<step>\d+)\]\s+(?P<dataset>\S+)\s+"
    r"mean_reward=(?P<mean_reward>[-\d.]+)\s+"
    r"std_reward=(?P<std_reward>[-\d.]+)\s+"
    r"task_pass_rate@1=(?P<pass1>[-\d.]+)%\s+"
    r"task_pass_rate@4=(?P<pass4>[-\d.]+)%\s+"
    r"n_tasks=(?P<n_tasks>\d+)\s+"
    r"n_rollouts=(?P<n_rollouts>\d+)"
)


def parse_log(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.read_text().splitlines():
        m = LINE_RE.search(line)
        if not m:
            continue
        rows.append(
            {
                "step": int(m["step"]),
                "dataset": m["dataset"],
                "mean_reward": float(m["mean_reward"]),
                "std_reward": float(m["std_reward"]),
                "pass1": float(m["pass1"]),
                "pass4": float(m["pass4"]),
                "n_tasks": int(m["n_tasks"]),
                "n_rollouts": int(m["n_rollouts"]),
            }
        )
    df = pd.DataFrame(rows)
    # A restarted run can log a (step, dataset) pair twice; keep the last.
    df = df.drop_duplicates(subset=["step", "dataset"], keep="last")
    return df.sort_values(["dataset", "step"]).reset_index(drop=True)


frames = []
for (task, regime), rel in SOURCES.items():
    path = ROOT / rel
    df = parse_log(path)
    df["task"] = task
    df["regime"] = regime
    frames.append(df)
    span = (
        f"{int(df['step'].min())}..{int(df['step'].max())}"
        if len(df)
        else "(empty)"
    )
    dsets = ",".join(sorted(df["dataset"].unique())) if len(df) else "-"
    print(f"{task:8s} {regime:8s}  {rel}  steps={span}  n={len(df)}  [{dsets}]")

out = pd.concat(frames, ignore_index=True)[
    [
        "step",
        "task",
        "regime",
        "dataset",
        "mean_reward",
        "std_reward",
        "pass1",
        "pass4",
        "n_tasks",
        "n_rollouts",
    ]
]
out.to_csv(OUT, index=False)
print(f"wrote {OUT}  ({len(out)} rows)")

"""Collect the cocktail-vs-separate (v2) per-step training rewards.

This experiment compares one jointly-trained model against two single-task
specialists, all on Qwen3-8B with GRPO on a single 8-GPU node:

    Cocktail (joint)   : cocktail_results_v2
        AppWorld + AIME trained together in one model, per-step batch
        16 (AppWorld) + 16 (AIME).
        -> results_aime/train_results_aime.log
        -> results_appworld/train_results_appworld.log

    Separate AIME      : cocktail_results_v2_r075
        AIME-only run, per-step batch 32.
        -> results_aime/train_results_aime.log

    Separate AppWorld  : cocktail_results_v2_r025
        AppWorld-only run, per-step batch 32.
        -> results_appworld/train_results_appworld.log

Each log line looks like:

    [TRAIN @ step 12] client=aime  batch_size=128  mean_reward=0.6797 \
        std_reward=0.4666  success_rate=67.97%

The source dir lives in the agentjet codebase (override with the
COCKTAIL_V2_ROOT env var). Output -> fig/cocktail_vs_separate_v2.csv
(long format: step, task, regime, mean_reward, std_reward, success_rate).
"""
import os
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
OUT = HERE / "cocktail_vs_separate_v2.csv"

ROOT = Path(
    os.environ.get(
        "COCKTAIL_V2_ROOT",
        "/mnt/data_cpfs/qingxu.fu/alpha_auto_research/agentjet_codebase",
    )
)

# (task, regime) -> log file, relative to ROOT
SOURCES = {
    ("AIME", "Cocktail"): "cocktail_results_v2/results_aime/train_results_aime.log",
    ("AppWorld", "Cocktail"): "cocktail_results_v2/results_appworld/train_results_appworld.log",
    ("AIME", "Separate"): "cocktail_results_v2_r075/results_aime/train_results_aime.log",
    ("AppWorld", "Separate"): "cocktail_results_v2_r025/results_appworld/train_results_appworld.log",
}

LINE_RE = re.compile(
    r"\[TRAIN @ step (?P<step>\d+)\].*?"
    r"mean_reward=(?P<mean_reward>[-\d.]+)\s+"
    r"std_reward=(?P<std_reward>[-\d.]+)\s+"
    r"success_rate=(?P<success_rate>[-\d.]+)%"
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
                "mean_reward": float(m["mean_reward"]),
                "std_reward": float(m["std_reward"]),
                "success_rate": float(m["success_rate"]),
            }
        )
    df = pd.DataFrame(rows)
    # A restarted run can log a step twice; keep the last record per step.
    df = df.drop_duplicates(subset="step", keep="last").sort_values("step")
    return df.reset_index(drop=True)


frames = []
for (task, regime), rel in SOURCES.items():
    path = ROOT / rel
    df = parse_log(path)
    df["task"] = task
    df["regime"] = regime
    frames.append(df)
    print(
        f"{task:8s} {regime:8s}  {rel}  "
        f"steps={int(df['step'].min())}..{int(df['step'].max())}  n={len(df)}"
    )

out = pd.concat(frames, ignore_index=True)[
    ["step", "task", "regime", "mean_reward", "std_reward", "success_rate"]
]
out.to_csv(OUT, index=False)
print(f"wrote {OUT}  ({len(out)} rows)")

"""Extract framework-ablation training/eval curves into fig/ CSVs.

Reads the four per-arm result directories under
``agentjet_main/tutorial/opencode_build_aime/auto_research/results/fwabl/``
and emits two tidy CSVs that ``plot_framework_ablation.py`` consumes:

- ``framework_ablation_train.csv`` — (framework, step, mean_reward) per step
- ``framework_ablation_eval.csv``  — (framework, step, dataset, mean_reward)
  with one row per (eval-checkpoint, held-out dataset)
"""
import ast
import re
from pathlib import Path

import pandas as pd

ARMS = ["openai", "langchain", "agentscope", "rawhttp"]
RESULTS = Path(
    "/home/fuqingxu/cc-workspace/agentjet_research/agentjet_main"
    "/tutorial/opencode_build_aime/auto_research/results/fwabl"
)
HERE = Path(__file__).parent


def parse_train(arm: str) -> pd.DataFrame:
    path = RESULTS / arm / "train_results.md"
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        d = ast.literal_eval(line)
        step = d.get("training/global_step")
        r = d.get("critic/rewards/mean")
        if step is not None and r is not None:
            rows.append({"framework": arm, "step": int(step), "mean_reward": float(r)})
    df = pd.DataFrame(rows).drop_duplicates("step", keep="last").sort_values("step")
    return df


def parse_eval(arm: str) -> pd.DataFrame:
    path = RESULTS / arm / "val_results.md"
    rows = []
    cur = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        m = re.match(r"##\s+Step\s+(\d+)", line)
        if m:
            if cur:
                rows.append(cur)
            cur = {"framework": arm, "step": int(m.group(1))}
            continue
        for key in ("dataset", "mean_reward"):
            if line.startswith(f"- {key}:"):
                v = line.split(":", 1)[1].strip()
                cur[key] = float(v) if key == "mean_reward" else v
    if cur:
        rows.append(cur)
    df = pd.DataFrame(rows).dropna(subset=["dataset", "mean_reward"])
    df = df.drop_duplicates(["step", "dataset"], keep="last").sort_values(["step", "dataset"])
    return df


train_all = pd.concat([parse_train(a) for a in ARMS], ignore_index=True)
eval_all = pd.concat([parse_eval(a) for a in ARMS], ignore_index=True)

train_all.to_csv(HERE / "framework_ablation_train.csv", index=False)
eval_all.to_csv(HERE / "framework_ablation_eval.csv", index=False)

print(f"wrote {HERE / 'framework_ablation_train.csv'}  ({len(train_all)} rows)")
print(f"wrote {HERE / 'framework_ablation_eval.csv'}   ({len(eval_all)} rows)")
print("\nper-arm train step range:")
print(train_all.groupby("framework")["step"].agg(["min", "max", "count"]))
print("\nper-arm eval checkpoints:")
print(eval_all.groupby("framework")["step"].nunique())

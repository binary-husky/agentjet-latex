"""Fetch the timeline-merging ablation curves from the AgentJet SwanLab cloud.

Two runs of the same AppWorld swarm RL task, identical except for the
timeline-merging switch:

    Without timeline merging (token-level baseline):
        cloud-20.agent-matrix.com `fuqingxu/example_appworld_swarm`
        run `d1aw85avk30timfqgxwqy`  (appworld_swarm_tlstudy2_qwen3orignal_token)

    With timeline merging (text-level merge):
        cloud-20.agent-matrix.com `fuqingxu/example_appworld_swarm`
        run `spuf2t4dyiwl6mgggwej8`  (appworld_swarm_tlstudy2_text)

This host is the private agent-matrix deployment, so we keep the shell's
SWANLAB_* env vars (do NOT override to swanlab.cn). Output ->
fig/timeline_merging_metrics.csv (long format: step, metric, value, run).
"""
import os
from pathlib import Path

import pandas as pd
import swanlab

HERE = Path(__file__).parent
OUT = HERE / "timeline_merging_metrics.csv"

USERNAME = "fuqingxu"
PROJECT = "example_appworld_swarm"
RUNS = {
    "Without timeline merging": "d1aw85avk30timfqgxwqy",
    "With timeline merging": "spuf2t4dyiwl6mgggwej8",
}
KEYS = ["critic/real_reward", "critic/llm_call_cnt", "timing_s/update_actor"]

api = swanlab.OpenApi(api_key=os.environ["SWANLAB_API_KEY"])

frames = []
for label, exp_id in RUNS.items():
    r = api.get_metrics(exp_id=exp_id, keys=KEYS)
    assert r.code == 200, f"{label}: {r.errmsg}"
    df = r.data.reset_index()  # `step` becomes a column
    drop = [c for c in df.columns if c.endswith("_timestamp")]
    df = df.drop(columns=drop)
    long = df.melt(id_vars="step", value_vars=KEYS, var_name="metric", value_name="value")
    long["run"] = label
    long = long.dropna(subset=["value"])
    frames.append(long)
    print(f"{label:26s} {exp_id}  steps={int(df['step'].min())}..{int(df['step'].max())}  n={len(df)}")

out = pd.concat(frames, ignore_index=True)
out.to_csv(OUT, index=False)
print(f"wrote {OUT}  ({len(out)} rows)")

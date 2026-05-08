"""Performance stability across git versions.

Pulls per-version benchmark results from
    https://benchmark-report.agent-matrix.com/get_test_result_efficient
parses the per-step rolling-average reward emitted by `[TestProbe] Step N: ...`
in the run log, and plots one line per benchmark experiment with reported_at on
the x-axis and the reward at a fixed step on the y-axis.

Step picks (one fixed step per experiment, matching the per-benchmark
expectation tables in tests/bench/benchmark_*/benchmark_*.py):

    benchmark_math_verl       -> step 30   (window 5)
    benchmark_appworld_verl   -> step 30   (window 5)
    benchmark_countdown_verl  -> step 120  (window 30)
    benchmark_frozenlake_verl -> step 200  (window 20)
    benchmark_learn2ask_verl  -> step 100  (window 20)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

HERE = Path(__file__).parent
DATA_DIR = HERE / "benchmark_stability_data"
OUT_PDF = HERE / "fig_benchmark_stability.pdf"
OUT_PNG = HERE / "fig_benchmark_stability.png"

SENTINEL_HIGH = 99999.0  # placeholder used in tests/bench for "no upper bound"

# Step picks + reward_expectation bounds copied from
# tests/bench/benchmark_*/benchmark_*.py.
EXPERIMENTS = {
    "benchmark_math_verl":       {"step":  30, "low": 0.85, "high": SENTINEL_HIGH, "label": "math"},
    "benchmark_appworld_verl":   {"step":  30, "low": 0.00, "high": SENTINEL_HIGH, "label": "appworld"},
    "benchmark_countdown_verl":  {"step": 120, "low": 0.50, "high": SENTINEL_HIGH, "label": "countdown"},
    "benchmark_frozenlake_verl": {"step": 200, "low": 0.00, "high": SENTINEL_HIGH, "label": "frozenlake"},
    "benchmark_learn2ask_verl":  {"step": 100, "low": 2.50, "high": SENTINEL_HIGH, "label": "learn2ask"},
}

PROBE_RE = re.compile(
    r"\[TestProbe\] Step (\d+): local average reward over last "
    r"self\.reward_expectation_avg_window steps: ([\d.]+),"
)


def load_pages() -> list[dict]:
    pages = sorted(DATA_DIR.glob("bench_data_p*.json"))
    if not pages:
        raise FileNotFoundError(
            f"No cached pages under {DATA_DIR}. Fetch them first, e.g.\n"
            "  for p in 1 2 3 4 5; do curl -sL "
            "'https://benchmark-report.agent-matrix.com/get_test_result_efficient?page='$p "
            "-o fig/benchmark_stability_data/bench_data_p$p.json; done"
        )
    out: list[dict] = []
    for path in pages:
        out.extend(json.loads(path.read_text())["data"])
    return out


def parse_step_reward(log: str, step: int) -> float | None:
    for m in PROBE_RE.finditer(log):
        if int(m.group(1)) == step:
            return float(m.group(2))
    return None


def build_dataframe() -> pd.DataFrame:
    rows: list[dict] = []
    for entry in load_pages():
        git_hash = entry["git_hash"]
        for tgt in entry["target_array"]:
            name = tgt["target"]
            if name not in EXPERIMENTS:
                continue
            if tgt["status"] != "successful":
                continue
            if "reported_at" not in tgt:
                continue
            reward = parse_step_reward(tgt["log"], EXPERIMENTS[name]["step"])
            if reward is None:
                continue
            rows.append(
                {
                    "git_hash": git_hash[:8],
                    "target": name,
                    "label": EXPERIMENTS[name]["label"],
                    "reported_at": pd.to_datetime(tgt["reported_at"]),
                    "reward": reward,
                }
            )
    df = pd.DataFrame(rows).sort_values("reported_at").reset_index(drop=True)
    return df


def _fmt_high(high: float) -> str:
    return r"$\infty$" if high >= SENTINEL_HIGH else f"{high:g}"


def plot(df: pd.DataFrame) -> None:
    sns.set_theme(context="paper", style="whitegrid", font_scale=1.0)
    palette = sns.color_palette("tab10", n_colors=len(EXPERIMENTS))

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    handles, labels = [], []
    for color, (target, cfg) in zip(palette, EXPERIMENTS.items()):
        sub = df[df["target"] == target]
        if sub.empty:
            continue
        line, = ax.plot(
            sub["reported_at"],
            sub["reward"],
            marker="o",
            markersize=4.5,
            linewidth=1.4,
            color=color,
        )
        # Lower bound from reward_expectation — drawn as a dashed line in
        # the same color when it is meaningful (>0). Upper bound is the
        # sentinel "no upper bound" for every current experiment.
        if cfg["low"] > 0:
            ax.axhline(cfg["low"], color=color, linestyle="--", linewidth=0.9, alpha=0.7)
        handles.append(line)
        labels.append(
            f"{cfg['label']} (step {cfg['step']}; expect [{cfg['low']:g}, "
            f"{_fmt_high(cfg['high'])}])"
        )

    ax.set_xlabel("Test report time")
    ax.set_ylabel(r"Local-avg reward at fixed step")
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    fig.autofmt_xdate(rotation=30, ha="right")
    ax.set_title(
        "Per-benchmark reward stability across git versions "
        "(dashed = expected lower bound)",
        fontsize=10,
    )
    ax.legend(handles, labels, loc="center left", bbox_to_anchor=(1.01, 0.5),
              frameon=True, fontsize=8.5, title="benchmark (expected range)")
    fig.tight_layout()

    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=200)
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")


def main() -> None:
    df = build_dataframe()
    print(f"Parsed {len(df)} reward points across {df['target'].nunique()} experiments.")
    print(df.groupby("target")["reward"].agg(["count", "mean", "std", "min", "max"]).round(4))
    df.to_csv(HERE / "fig_benchmark_stability.csv", index=False)
    plot(df)


if __name__ == "__main__":
    main()

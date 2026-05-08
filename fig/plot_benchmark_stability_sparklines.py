"""Sparkline view of per-benchmark reward stability across git versions.

Sibling of `plot_benchmark_stability.py` — same data source, different layout.
Renders one short line panel per benchmark, stacked with a shared time axis at
the bottom. Each panel has its own y-scale (so different reward scales no
longer compete) and a dashed reference line at the benchmark's expected
lower bound from `tests/bench/benchmark_*/benchmark_*.py`'s
`reward_expectation`.

Outputs:
    fig/fig_benchmark_stability_sparklines.pdf
    fig/fig_benchmark_stability_sparklines.png
    fig/fig_benchmark_stability_sparklines.csv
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
OUT_PDF = HERE / "fig_benchmark_stability_sparklines.pdf"
OUT_PNG = HERE / "fig_benchmark_stability_sparklines.png"
OUT_CSV = HERE / "fig_benchmark_stability_sparklines.csv"

SENTINEL_HIGH = 99999.0  # placeholder used in tests/bench for "no upper bound"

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
    return pd.DataFrame(rows).sort_values("reported_at").reset_index(drop=True)


def _fmt_high(high: float) -> str:
    return r"$\infty$" if high >= SENTINEL_HIGH else f"{high:g}"


def plot(df: pd.DataFrame) -> None:
    sns.set_theme(context="paper", style="whitegrid", font_scale=0.9)
    palette = sns.color_palette("tab10", n_colors=len(EXPERIMENTS))

    n = len(EXPERIMENTS)
    # Compact sparkline rows: short height per row, shared x.
    fig, axes = plt.subplots(
        n, 1,
        figsize=(8.4, 0.95 * n + 0.7),
        sharex=True,
        gridspec_kw={"hspace": 0.35},
    )
    if n == 1:
        axes = [axes]

    # Compute global x-range across all benchmarks for consistent placement.
    xmin = df["reported_at"].min()
    xmax = df["reported_at"].max()

    for ax, color, (target, cfg) in zip(axes, palette, EXPERIMENTS.items()):
        sub = df[df["target"] == target]
        ax.set_xlim(xmin, xmax)

        if not sub.empty:
            ax.plot(
                sub["reported_at"],
                sub["reward"],
                marker="o",
                markersize=3.5,
                linewidth=1.2,
                color=color,
            )
            mean = sub["reward"].mean()
            std = sub["reward"].std()
            n_pts = len(sub)
        else:
            mean = std = float("nan")
            n_pts = 0

        # Expected-range reference: dashed line at `low` (only if non-zero,
        # so we don't clutter benchmarks where the lower bound is trivially 0).
        if cfg["low"] > 0:
            ax.axhline(cfg["low"], color=color, linestyle="--",
                       linewidth=0.9, alpha=0.65)

        # Tight per-row y-range so noise is visible without exaggerating.
        if n_pts > 0:
            lo, hi = sub["reward"].min(), sub["reward"].max()
            pad = max(0.06 * abs(mean), 1.5 * std, 1e-3)
            y_lo = min(lo, cfg["low"]) - pad if cfg["low"] > 0 else lo - pad
            y_hi = hi + pad
            ax.set_ylim(y_lo, y_hi)

        # Row label on the left margin (benchmark + step).
        row_label = f"{cfg['label']}\nstep {cfg['step']}"
        ax.set_ylabel(row_label, rotation=0, ha="right", va="center",
                      fontsize=8.5, labelpad=12)

        # Right-side annotation: expected range + observed stats.
        ann = (
            f"expect [{cfg['low']:g}, {_fmt_high(cfg['high'])}]   "
            f"n={n_pts}, mean={mean:.3f}, std={std:.3f}"
        )
        ax.text(1.005, 0.5, ann, transform=ax.transAxes,
                fontsize=7.5, va="center", ha="left", color="#444")

        # Compact tick labels: only a couple of y-ticks per panel.
        ax.tick_params(axis="y", labelsize=7)
        ax.locator_params(axis="y", nbins=3)

    axes[-1].set_xlabel("Test report time")
    axes[-1].xaxis.set_major_locator(mdates.AutoDateLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    fig.autofmt_xdate(rotation=30, ha="right")

    fig.suptitle(
        "Per-benchmark reward sparklines across git versions "
        "(dashed = expected lower bound)",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 0.78, 0.96))

    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=200)
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")


def main() -> None:
    df = build_dataframe()
    print(f"Parsed {len(df)} reward points across {df['target'].nunique()} experiments.")
    print(df.groupby("target")["reward"].agg(["count", "mean", "std", "min", "max"]).round(4))
    df.to_csv(OUT_CSV, index=False)
    plot(df)


if __name__ == "__main__":
    main()

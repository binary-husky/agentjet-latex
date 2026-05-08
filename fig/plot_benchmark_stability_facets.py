"""Faceted view of per-benchmark reward stability across git versions.

Sibling of `plot_benchmark_stability.py` and
`plot_benchmark_stability_sparklines.py`. Same data source, different layout:

    x   = training step (within a single run)
    y   = local-average reward (rolling-avg with each benchmark's expected
          window from `tests/bench/benchmark_*/benchmark_*.py`)
    hue = benchmark
    col = date the run was reported (one facet per report date)

Successful runs only — failed/running jobs are dropped before plotting.

Outputs:
    fig/fig_benchmark_stability_facets.pdf
    fig/fig_benchmark_stability_facets.png
    fig/fig_benchmark_stability_facets.csv
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns

HERE = Path(__file__).parent
DATA_DIR = HERE / "benchmark_stability_data"
OUT_PDF = HERE / "fig_benchmark_stability_facets.pdf"
OUT_PNG = HERE / "fig_benchmark_stability_facets.png"
OUT_CSV = HERE / "fig_benchmark_stability_facets.csv"

# Commit allowlist: only these git versions are plotted, and the column facet
# uses the *commit date* (computed from the relative ages provided alongside
# each hash) — not the dashboard's `reported_at` field, which can lag the
# commit by days/weeks. Reference time is fixed for reproducibility.
REFERENCE_NOW = datetime(2026, 5, 7, 16, 0, 0, tzinfo=timezone.utc)
COMMIT_AGES = [
    # (full_git_hash, days, hours, minutes, seconds) ago at REFERENCE_NOW
    ("0baaf2fb0defc62aacd792f956a95914cc30a9b9",  5, 12, 10, 10),
    ("694752ed59ae490cb571638286bb677403ef44c2", 42,  9,  2, 36),
    ("504c5e489632d44042efb1b4b13e315527b1ad8c", 57,  9, 57, 18),
    ("642eddc19508402af4b7f19f11175c6356d34156", 63, 23, 58, 15),
    ("69c62eb304e53625230bf96524a77086fa22ec7d", 65, 17, 23, 56),
    ("ef4adc770c2ddbf0b39aaae43bcdd4fa6f25edeb", 80, 16, 39,  4),
    ("3bb6f2903b3774df3e71fceb7e0512d2e5152e4f", 96, 13,  3, 18),
]
COMMIT_DATE: dict[str, datetime] = {
    h: REFERENCE_NOW - timedelta(days=d, hours=hh, minutes=mm, seconds=ss)
    for h, d, hh, mm, ss in COMMIT_AGES
}

# Per-benchmark `reward_expectation_avg_window` and full `reward_expectation`
# table (low/high per checkpoint step) copied from
# tests/bench/benchmark_*/benchmark_*.py.
SENTINEL_HIGH = 99999.0
EXPERIMENTS = {
    "benchmark_math_verl": {
        "label": "math",
        "window": 5,
        "low_high": {5: (0.10, SENTINEL_HIGH), 10: (0.45, SENTINEL_HIGH),
                     20: (0.68, SENTINEL_HIGH), 30: (0.85, SENTINEL_HIGH)},
    },
    "benchmark_appworld_verl": {
        "label": "appworld",
        "window": 5,
        "low_high": {5: (0.0, SENTINEL_HIGH), 10: (0.0, SENTINEL_HIGH),
                     20: (0.0, SENTINEL_HIGH), 30: (0.0, SENTINEL_HIGH)},
    },
    "benchmark_countdown_verl": {
        "label": "countdown",
        "window": 30,
        "low_high": {30: (0.30, SENTINEL_HIGH), 60: (0.40, SENTINEL_HIGH),
                     90: (0.45, SENTINEL_HIGH), 120: (0.50, SENTINEL_HIGH),
                     150: (0.55, SENTINEL_HIGH)},
    },
    "benchmark_frozenlake_verl": {
        "label": "frozenlake",
        "window": 20,
        "low_high": {50: (0.0, SENTINEL_HIGH), 100: (0.0, SENTINEL_HIGH),
                     150: (0.0, SENTINEL_HIGH), 200: (0.0, SENTINEL_HIGH)},
    },
    "benchmark_learn2ask_verl": {
        "label": "learn2ask",
        "window": 20,
        "low_high": {50: (2.3, SENTINEL_HIGH), 100: (2.5, SENTINEL_HIGH),
                     200: (2.6, SENTINEL_HIGH)},
    },
}

# Match dense per-step lines like:
#   Step 12: reward logged, [r1, r2, ..., r12].
STEP_LINE_RE = re.compile(r"Step (\d+): reward logged, \[([^\]]*)\]")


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


def parse_reward_series(log: str) -> np.ndarray | None:
    """Return the per-step raw-reward sequence parsed from the run log.

    The TestProbe logs every step as `Step N: reward logged, [r1, ..., rN]`.
    We take the last (longest) such line: it carries the full sequence up to
    the final logged step.
    """
    matches = list(STEP_LINE_RE.finditer(log))
    if not matches:
        return None
    last = matches[-1]
    n = int(last.group(1))
    raw = last.group(2).strip()
    if not raw:
        return None
    arr = np.fromstring(raw, sep=",")
    if arr.size != n:
        return None
    return arr


def rolling_avg(arr: np.ndarray, window: int) -> np.ndarray:
    """Rolling mean matching `BenchmarkProbe`'s local-average semantics:
    at step k, average over `arr[max(0, k-window+1):k+1]`."""
    out = np.empty_like(arr, dtype=float)
    for k in range(arr.size):
        lo = max(0, k - window + 1)
        out[k] = arr[lo:k + 1].mean()
    return out


def build_dataframe() -> pd.DataFrame:
    rows: list[dict] = []
    for entry in load_pages():
        git_hash = entry["git_hash"]
        # Allowlist: only the specific commits we want to display.
        if git_hash not in COMMIT_DATE:
            continue
        commit_dt = COMMIT_DATE[git_hash]
        for tgt in entry["target_array"]:
            name = tgt["target"]
            if name not in EXPERIMENTS:
                continue
            # Successful runs only: skip running/fail/etc.
            if tgt.get("status") != "successful":
                continue
            arr = parse_reward_series(tgt["log"])
            if arr is None or arr.size == 0:
                continue
            cfg = EXPERIMENTS[name]
            smoothed = rolling_avg(arr, cfg["window"])
            commit_date = commit_dt.date().isoformat()
            for step_idx, val in enumerate(smoothed, start=1):
                rows.append({
                    "git_hash": git_hash[:8],
                    "target": name,
                    "label": cfg["label"],
                    "commit_date": commit_date,
                    "commit_dt": commit_dt,
                    "step": step_idx,
                    "reward": float(val),
                })
    df = pd.DataFrame(rows)
    return df.sort_values(["commit_dt", "label", "step"]).reset_index(drop=True)


def plot(df: pd.DataFrame) -> None:
    sns.set_theme(context="paper", style="whitegrid", font_scale=0.85)
    palette = dict(zip(
        [cfg["label"] for cfg in EXPERIMENTS.values()],
        sns.color_palette("tab10", n_colors=len(EXPERIMENTS)),
    ))
    label_order = [cfg["label"] for cfg in EXPERIMENTS.values()]
    # Order columns by commit date (oldest -> newest, left -> right).
    date_to_dt = df.groupby("commit_date")["commit_dt"].min().to_dict()
    date_order = sorted(date_to_dt, key=lambda d: date_to_dt[d])
    # Map date -> short hash for column title.
    date_to_hash = (
        df.sort_values("commit_dt").groupby("commit_date")["git_hash"]
        .first().to_dict()
    )

    # External grid: row = benchmark task, col = commit date.
    # Per-row sharex/sharey lets each benchmark live on its own scale
    # (math/appworld stop at step 30; frozenlake/learn2ask reach step 200).
    g = sns.relplot(
        data=df,
        kind="line",
        x="step",
        y="reward",
        hue="label",
        hue_order=label_order,
        palette=palette,
        row="label",
        row_order=label_order,
        col="commit_date",
        col_order=date_order,
        height=1.3,
        aspect=1.45,
        facet_kws={"sharex": "row", "sharey": "row", "margin_titles": True},
        linewidth=1.3,
        legend=False,
    )

    # Let seaborn's margin_titles handle row labels on the right; we just
    # rewrite the column title (top row only) to "<date>\n<short-hash>"
    # and color the right-margin row label to match the line color.
    g.set_titles(col_template="{col_name}", row_template="{row_name}")
    n_rows, n_cols = g.axes.shape
    for j, date in enumerate(date_order):
        g.axes[0, j].set_title(f"{date}\n{date_to_hash[date]}", fontsize=8)
    for i in range(1, n_rows):
        for j in range(n_cols):
            g.axes[i, j].set_title("")
    # Color the seaborn-placed right-margin row labels to match line color.
    for i, lbl in enumerate(label_order):
        for txt in g.axes[i, -1].texts:
            if txt.get_text() == lbl:
                txt.set_color(palette[lbl])
                txt.set_fontweight("bold")
                txt.set_fontsize(9)

    g.set_axis_labels("training step", "local-avg reward")
    for ax in g.axes.flatten():
        ax.tick_params(axis="both", labelsize=7)
    # Show the y-axis label only on the leftmost column (avoid clutter), and
    # align them across rows so the text starts at the same x position.
    for i in range(n_rows):
        for j in range(n_cols):
            if j != 0:
                g.axes[i, j].set_ylabel("")
    g.figure.align_ylabels(g.axes[:, 0])

    # Add breathing room so the multi-line column titles and right-margin
    # row labels don't collide with neighbouring panels.
    g.figure.subplots_adjust(hspace=0.45, wspace=0.18, right=0.94, top=0.92)

    g.figure.savefig(OUT_PDF, bbox_inches="tight")
    g.figure.savefig(OUT_PNG, bbox_inches="tight", dpi=180)
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")


def main() -> None:
    df = build_dataframe()
    print(f"Parsed {len(df)} (step, reward) rows across "
          f"{df['target'].nunique()} benchmarks "
          f"and {df['commit_date'].nunique()} commit dates.")
    df.to_csv(OUT_CSV, index=False)
    plot(df)


if __name__ == "__main__":
    main()

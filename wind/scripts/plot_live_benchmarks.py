"""Slide figures: live forecasting benchmarks, and our TS-Arena entries on its leaderboard.

1. ``live_benchmarks``: TS-Arena, Impermanent and CREF compared (text table).
   Sources: TS-Arena paper arXiv 2512.20761, its challenge definitions and API;
   Impermanent arXiv 2603.08707 (Table 1, sections 3-4); CREF NeurIPS 2026 poster
   abstract (fields not in the abstract are marked "not stated").
2. ``ts_arena_leaderboard``: arena scores with 95% intervals for every ranked entry
   on TS-Arena's global leaderboard (``/api/v1/models/arena-scores``, read-only),
   foundation models grey, statistical and ML entries highlighted, ours labelled.

    python scripts/plot_live_benchmarks.py --scores <arena-scores.json> --out results/slides/live
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE, INK, INK2, RULE, BAND, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#d6d5d0", "#eef3fb", "#e4e3df"
OURS, STAT, FM = "#2a78d6", "#eb6834", "#b9b8b2"

COLS = ["TS-Arena", "Impermanent", "CREF"]
ROWS = [
    ("Who", ["Paderborn University\n(arXiv 2512.20761)", "TimeCopilot, Mila, ELLIS Tübingen\n(arXiv 2603.08707, 2026)",
             "AutoGluon / Amazon team\n(NeurIPS 2026)"]),
    ("Data", ["energy and fuel prices: SMARD,\nGridstatus, Fingrid, Tankerkoenig", "GitHub activity (GH Archive):\n400 repos × 4 event types",
              "30 public APIs, 45 tasks;\nmultivariate, with covariates"]),
    ("Frequency\nand horizon", ["15-min (96 steps) and hourly\n(24 or 72 steps); 16 challenges", "hourly 24, daily 7,\nweekly 1, monthly 1",
                                "diverse frequencies\n(details not in the abstract)"]),
    ("Context", ["last 1,000 points", "max 1,024 / 512 / 114 / 24\n(hourly → monthly)", "not stated in the abstract"]),
    ("Cadence", ["daily rounds", "cutoffs one horizon apart;\nupdated weekly", "runs continuously"]),
    ("Who runs\nthe models", ["Reference Track: platform runs\ncontainers; Open Track: you upload", "organisers run open-weight\nmodels only", "open for new models to join"]),
    ("Score", ["MASE → arena score with\nbootstrap CI; quantile board", "MASE, scaled CRPS vs zero model;\nhierarchical mean rank",
               "not stated in the abstract"]),
    ("Entries", ["61 ranked: ~50 foundation / deep,\n7 statistical and baselines, 3 ours", "11: 4 foundation models,\n5 statistical, 3 baselines",
                 "agents, LLM-based and\nforecasting models"]),
    ("Headline", ["foundation models lead;\nstable scores over a year", "foundation models top four\n(early snapshot)",
                  "agents collapse in real time:\nretrieval leakage on history"]),
]


def table(out: Path):
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    fig, ax = plt.subplots(figsize=(16, 9.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.axis("off")
    xs = [0, 2.0, 6.0, 9.85]
    for x, c in zip(xs[1:], COLS):
        ax.text(x, -0.45, c, ha="left", va="center", fontsize=14.5, fontweight="bold")
    ax.plot([0, 13.4], [-0.05, -0.05], color=INK2, lw=1.2)
    for i, (name, vals) in enumerate(ROWS):
        if name in ("Context", "Who runs\nthe models"):
            ax.add_patch(plt.Rectangle((0, i), 13.4, 1, facecolor=BAND, lw=0, zorder=0))
        ax.text(xs[0], i + 0.5, name, ha="left", va="center", fontsize=12.5, fontweight="bold", linespacing=1.15)
        for x, v in zip(xs[1:], vals):
            ax.text(x, i + 0.5, v, ha="left", va="center", fontsize=11.3, linespacing=1.25,
                    color=INK2 if "not stated" in v else INK)
        ax.plot([0, 13.4], [i + 1, i + 1], color=RULE, lw=0.9)
    ax.set_xlim(-0.05, 13.45)
    ax.set_ylim(len(ROWS) + 0.9, -1.25)
    ax.text(0, -1.2, "Live benchmarks: forecasts are made before the truth exists", fontsize=16.5, va="bottom")
    ax.text(0, len(ROWS) + 0.2,
            "Leakage is ruled out by design, but new protocol choices appear: short contexts (24 to 1,024 points), one domain each "
            "for TS-Arena and Impermanent,\nand new ranking schemes. CREF details beyond its abstract were not available. "
            "Sources: arXiv 2512.20761 and the TS-Arena API; arXiv 2603.08707; NeurIPS 2026 poster 139433.",
            fontsize=10, color=INK2, va="top")
    save(fig, out / "live_benchmarks")


def leaderboard(scores: Path, out: Path):
    d = pd.DataFrame(json.load(open(scores))["rankings"])
    d = d[(d.scope_type == "global") & d["rank"].notna()].sort_values("score")
    date = d.calculation_date.iloc[0]
    stat_names = {"AutoARIMA", "AutoETS", "Prophet", "MLForecast", "seasonal-naive", "seasonal-average",
                  "simple-moving-average"}
    fig, ax = plt.subplots(figsize=(12, 13.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ys = np.arange(len(d))
    for y, r in zip(ys, d.itertuples()):
        ours = r.model_name.startswith("aeon/")
        c = OURS if ours else (STAT if r.model_name in stat_names else FM)
        ax.plot([r.ci_lower, r.ci_upper], [y, y], color=c, lw=2.2 if ours else 1.6, solid_capstyle="round")
        ax.scatter([r.score], [y], s=60 if ours else 30, color=c, zorder=3, edgecolor=SURFACE, linewidth=0.8)
    labels = [f"{n}  ({int(rk)})" for n, rk in zip(d.model_name, d["rank"])]
    ax.set_yticks(ys, labels, fontsize=9.5)
    for t, n in zip(ax.get_yticklabels(), d.model_name):
        if n.startswith("aeon/"):
            t.set_color(OURS)
            t.set_fontweight("bold")
        elif n in stat_names:
            t.set_color(STAT)
        else:
            t.set_color(INK2)
    ax.set_ylim(-1, len(d))
    ax.set_xlabel("Arena score (higher is better), 95% interval")
    handles = [plt.Line2D([], [], color=OURS, marker="o", lw=2, label="ours (aeon, Open Track)"),
               plt.Line2D([], [], color=STAT, marker="o", lw=2, label="statistical / ML (others) and baselines"),
               plt.Line2D([], [], color=FM, marker="o", lw=2, label="foundation and other models")]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=10.5)
    ax.set_title(f"TS-Arena global leaderboard, {date}: {len(d)} ranked entries (overall place in brackets)",
                 loc="left", fontsize=13.5, pad=12)
    fig.text(0.01, 0.003, "Our entries (Open Track, uploaded by cron since 3 November): 4 weeks played, about 40% of rounds in the last "
             "30 days; others have played up to 99 weeks.\nSource: ts-arena.live /api/v1/models/arena-scores.",
             fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    save(fig, out / "ts_arena_leaderboard")


def save(fig, path: Path):
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}.png/.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    table(args.out)
    leaderboard(args.scores, args.out)


if __name__ == "__main__":
    main()

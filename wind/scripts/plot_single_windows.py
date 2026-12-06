"""Slide figure: one-step error against training-window length (single windows).

For SCUM, AutoETS and AutoARIMA, relative MAE (vs naive, geometric mean) when the
forecaster is fitted to only the last w points, for each w in the grid, with the
whole-series fit as a dashed line and the window combination (median of the better
half) as a star; now WIND: the median over all windows. LSSH-98 and long M4 series; values from the window-paper summaries.

    python scripts/plot_single_windows.py --out results/slides/windows
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper"))
from paper_collections import keep as _keep  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE, INK, INK2, GRIDC = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COL = {"SCUM": "#1baf7a", "AutoETS": "#2a78d6", "AutoARIMA": "#eb6834"}   # validated slots 3, 1, 2
R = Path("results/aeon-8585c7bf")


def summary(p: Path, drop_daily: bool) -> pd.DataFrame:
    """Geometric mean relative MAE per forecaster and method (column ``all``), from per_problem.csv; long M4
    without its daily series (paper/paper_collections.py)."""
    d = pd.read_csv(p)
    if drop_daily:   # long M4 without its daily series and LSSH-98's (paper/paper_collections.py)
        d = d[[_keep(p, "m4long") for p in d.problem]]
    rows = []
    for f, x in d.groupby("forecaster"):
        for m in [c for c in x.columns if c == "full" or c == "median" or c.startswith("w=")]:
            v = x[m].replace([np.inf, -np.inf], np.nan).dropna()
            v = v[v > 0]
            rows.append(dict(forecaster=f, method=m, all=float(np.exp(np.log(v).mean()))))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--paper", action="store_true", help="no title or footnote; PDF only")
    args = ap.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": INK,
                         "axes.edgecolor": GRIDC, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.0), facecolor=SURFACE)
    for ax, (title, p) in zip(axes, [("LSSH-98 (98 long series)", R / "lssh99-window-all/per_problem.csv"),
                                     ("Long M4 series (423)", R / "m4long-window/per_problem.csv")]):
        d = summary(p, drop_daily="m4long" in str(p))
        ax.set_facecolor(SURFACE)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(True, color=GRIDC, lw=0.8)
        ax.set_axisbelow(True)
        for f, c in COL.items():
            g = d[d.forecaster == f].set_index("method")["all"]
            ws = sorted(int(m[2:]) for m in g.index if m.startswith("w="))
            ys = [g[f"w={w}"] for w in ws]
            ax.plot(ws, ys, color=c, lw=2.2, marker="o", markersize=5, label=f)
            ax.axhline(g["full"], color=c, lw=1.4, ls=(0, (4, 3)))
            ax.scatter([ws[-1] * 1.6], [g["median"]], marker="*", s=260, color=c, zorder=4,
                       edgecolor=SURFACE, linewidth=0.8)
            x = ws[-1] * (0.45 if f == "AutoARIMA" else 1.25)
            ax.text(x, g["full"], f"whole {g['full']:.3f}", va="top" if f == "AutoARIMA" else "bottom",
                    ha="right", fontsize=9.5, color=INK2)
        ax.set_xscale("log")
        ax.set_xticks([50, 100, 200, 500, 1000, 2000, 5000], ["50", "100", "200", "500", "1k", "2k", "5k"])
        ax.set_xlabel("Training window: last w points (log scale)")
        ax.set_ylabel("MAE relative to naive, one step ahead")
        ax.set_title(title, loc="left", fontsize=13.5, pad=10)

    handles = [plt.Line2D([], [], color=c, lw=2.2, marker="o", markersize=5, label=f) for f, c in COL.items()]
    handles += [plt.Line2D([], [], color=INK2, lw=1.4, ls=(0, (4, 3)), label="whole series"),
                plt.Line2D([], [], marker="*", lw=0, color=INK2, markersize=14, label="combination of all windows")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=11, bbox_to_anchor=(0.5, -0.01))
    if args.paper:
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        args.out.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out / "single_windows.pdf", facecolor="white", bbox_inches="tight")
        print(f"wrote {args.out}/single_windows.pdf")
        return
    fig.suptitle("Fitting to the whole series is not best: shorter windows win, and combining them wins more",
                 x=0.01, ha="left", fontsize=15, color=INK)
    fig.text(0.01, 0.07, "Lower is better. Each dot fits the forecaster to only the last w points (whole series where "
             "shorter); dashed: the whole series; star: WIND (median over all windows).\n"
             "M4 grid stops at 3,000 (few series are longer). Same 30 one-step test origins as the paper.",
             fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0.11, 1, 0.95))
    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(args.out / f"single_windows.{ext}", dpi=200, facecolor=SURFACE, bbox_inches="tight")
    print(f"wrote {args.out}/single_windows.png/.pdf")


if __name__ == "__main__":
    main()

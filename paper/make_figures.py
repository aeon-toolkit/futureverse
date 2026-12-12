"""Build the paper's figures (figures/*.pdf) from the committed result CSVs.

    python paper/make_figures.py
"""

from __future__ import annotations

import os

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).parent
PAPER = Path(os.environ.get("WIND_PAPER", Path.home() / "Papers" / "ijf-wind"))
RES = HERE.parent / "results" / "aeon-8585c7bf"
OUT = PAPER / "figures"
# highlighted forecasters, in fixed categorical order; the rest are grey context
HIGHLIGHT = {"RandF": "#2a78d6", "SCUM": "#eb6834", "AutoARIMA": "#1baf7a",
             "AutoETS": "#eda100", "Theta": "#e87ba4", "Naive2": "#008300",
             "TCNDiff": "#6250d6", "DrCIFDeltaY": "#e34948"}
CONTEXT = "#c3c2b7"


def hourly_rank_by_step() -> None:
    d = pd.read_csv(RES / "m4-league-horizon" / "hourly_rank_by_step.csv", index_col="step")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for m in d.columns.difference(list(HIGHLIGHT)):
        ax.plot(d.index, d[m], color=CONTEXT, lw=0.8, zorder=1)
    for m, c in HIGHLIGHT.items():
        ax.plot(d.index, d[m], color=c, lw=1.6, label=m, zorder=2)
    for k in (24, 48):
        ax.axvline(k, color="#888", lw=0.6, ls=":", zorder=0)
    ax.invert_yaxis()  # rank 1 (best) at the top
    ax.set_xlim(1, 48)
    ax.set_xticks([1, 6, 12, 18, 24, 30, 36, 42, 48])
    ax.set_xlabel("Forecast step (hours ahead)")
    ax.set_ylabel(f"Mean rank of absolute error (of {d.shape[1]})")
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(ncol=4, frameon=False, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, 1.16))
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "m4_hourly_rank_by_step.pdf", bbox_inches="tight")
    fig.savefig(RES / "m4-league-horizon" / "m4_hourly_rank_by_step.png", dpi=200,
                bbox_inches="tight")  # preview, kept out of the paper


GRID = [50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000, 7500]


def implied_weights(windows, n: int) -> np.ndarray:
    """Weight on lag k = 1..n (k = 1 the latest point) of the equal-weight mean of
    window means: sum over windows w >= k of 1 / (J w)."""
    k = np.arange(1, n + 1)
    ws = [w for w in windows if w < n] + [n]
    return sum((k <= w) / w for w in ws) / len(ws)


def memory_profile() -> None:
    """Implied weight on each past observation: window grid against alternatives."""
    n = 10_000
    k = np.arange(1, n + 1)
    grid = implied_weights(GRID, n)
    # exponential decay with the same weight on the latest 1,000 points
    target = grid[:1000].sum()
    lo, hi = 1e-6, 0.5
    for _ in range(100):
        a = (lo + hi) / 2
        e = a * (1 - a) ** (k - 1)
        e /= e.sum()
        lo, hi = (a, hi) if e[:1000].sum() < target else (lo, a)
    # AveW (Pesaran and Timmermann): as many windows as WIND (12 + whole), equally spaced from 0.1 n to n
    avew = implied_weights(np.linspace(0.1 * n, n, len(GRID) + 1).round().astype(int), n)
    curves = {"Window grid, equal weights": (grid, "#2a78d6", "-"),
              "AveW, 13 windows from $0.1n$ to $n$": (avew, "#6250d6", "-"),
              "Exponential, same weight on last 1,000": (e, "#eb6834", "-"),
              "Single window, $w=1{,}000$": (np.where(k <= 1000, 1 / 1000, np.nan), "#1baf7a", "-"),
              "Whole series": (np.full(n, 1 / n), "#eda100", "-")}
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for lab, (y, c, ls) in curves.items():
        ax.plot(k, y, color=c, lw=1.6, ls=ls, label=lab)
    # 1/k reference through the grid's weight at k = 100
    ax.plot(k, grid[99] * 100 / k, color="#888", lw=0.8, ls="--", label="$\\propto 1/k$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, n)
    ax.set_ylim(1e-6, 1e-1)
    ax.set_xlabel("Lag $k$ (observations before the forecast origin)")
    ax.set_ylabel("Implied weight $\\omega_k$")
    ax.grid(color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "memory_profile.pdf", bbox_inches="tight")
    fig.savefig(RES / "memory_profile.png", dpi=200, bbox_inches="tight")
    print(f"grid: weight on last 1000 = {target:.3f}; exponential rate {a:.5f} "
          f"(half-life {np.log(2) / -np.log(1 - a):.0f}); grid weight k=1 {grid[0]:.4f}, "
          f"k=100 {grid[99]:.5f}, k=1000 {grid[999]:.6f}, k=9000 {grid[8999]:.7f}; "
          f"exponential weight k=9000 {e[8999]:.2e}; AveW weight on last 1000 {avew[:1000].sum():.3f}, "
          f"k=1 {avew[0]:.6f}, k=9000 {avew[8999]:.2e}")


if __name__ == "__main__":
    hourly_rank_by_step()
    memory_profile()

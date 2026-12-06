"""Collection definitions for the WIND/SAIL paper.

Long M4 is the M4 series with at least 1,000 observations except the daily ones and the series that also
occur in LSSH-98 (hourly, weekly and monthly: 423 series). The 300 sampled daily series in the stores and the
40 shared with LSSH-98 (``m4long_in_lssh98.txt``, 38 of them not daily) are left out of every table and
figure. LSSH-98, GIFT-Eval and fev-bench are unchanged.
"""
from __future__ import annotations

from pathlib import Path

LONG_M4 = ("m4long", "Long M4")
IN_LSSH = frozenset(Path(__file__).with_name("m4long_in_lssh98.txt").read_text().split())


def keep(problem: str, coll: str) -> bool:
    """False for a long M4 daily series (M4 ids start with the frequency letter) or one also in LSSH-98."""
    p = str(problem)
    return not (coll in LONG_M4 and (p.startswith("D") or p in IN_LSSH))


def filt(df, coll: str, col: str = "problem"):
    """Rows of ``df`` whose ``col`` (or index, with col=None) is kept in collection ``coll``."""
    keys = df.index if col is None else df[col]
    return df[[keep(p, coll) for p in keys]]

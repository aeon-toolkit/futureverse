"""Calendar dates of the LSSH-98 series: match each series (aaltd CSVs, values only) to its original in
the Monash .tsf files (/local/ajb2u23/Data/Forecasting/monash-tsf) or the M4 .tsf files, by locating its
last 50 values, and give the calendar time of its first test origin (n - 30) and last point. M4 dates
from M4-info.csv (two-digit years: the latest century that ends by 2018). Writes lssh98_dates.csv.

    python scripts/lssh_dates.py --out results/aeon-8585c7bf/lssh98_dates.csv
"""
import argparse, os, re, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
os.environ["WINDOW_BENCHMARK"] = "lssh99"
from series_source import problems, load  # noqa: E402

MON = Path("/local/ajb2u23/Data/Forecasting/monash-tsf")
M4 = Path("/local/ajb2u23/Data/Forecasting/m4")
STEP = {"half_hourly": "30min", "hourly": "h", "daily": "D", "10_minutes": "10min", "minutely": "min",
        "weekly": "W", "monthly": "MS", "yearly": "YS", "quarterly": "QS", "4_seconds": "4s"}


def read_tsf(path):
    attrs, freq, rows, data = [], None, [], False
    with open(path, encoding="cp1252") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if not data:
                low = line.lower()
                if low.startswith("@attribute"):
                    attrs.append(line.split()[1])
                elif low.startswith("@frequency"):
                    freq = line.split()[1]
                elif low.startswith("@data"):
                    data = True
                continue
            parts = line.split(":")
            meta = dict(zip(attrs, parts[: len(attrs)]))
            vals = np.array([np.nan if v == "?" else float(v) for v in parts[len(attrs)].split(",")])
            rows.append((meta, vals))
    return freq, rows


def locate(y, x, k=50):
    """Index in x of the point matching y[-1], if the last k values of y occur in x."""
    tail = y[-k:]
    xs = np.nan_to_num(x, nan=-1e300)
    cand = np.flatnonzero(np.isclose(xs, tail[-1], rtol=0, atol=1e-6 * max(1, abs(tail[-1]))))
    for c in cand[::-1]:
        if c >= k - 1 and np.allclose(xs[c - k + 1: c + 1], tail, rtol=1e-6, atol=1e-6):
            return int(c)
    return None


def m4_info():
    info = pd.read_csv(M4 / "official/M4-info.csv").set_index("M4id")
    return info


ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()
probs = [p for p in problems() if p not in ("wind_farms_minutely_dataset_without_missing_values_T2",
                                             "wind_farms_minutely_dataset_without_missing_values_T5")]
cache, out = {}, []
info = m4_info()
for p in probs:
    ds = re.sub(r"_T\d+$", "", p)
    y = load(p)
    rec = dict(problem=p, dataset=ds, n=y.size)
    if ds.startswith("m4_"):
        f = M4 / f"{ds}.tsf"
    else:
        f = MON / f"{ds}.tsf"
    if f not in cache:
        cache[f] = read_tsf(f)
    freq, rows = cache[f]
    for meta, x in rows:
        c = locate(y, x)
        if c is None:
            continue
        rec.update(series=meta.get("series_name"), offset_end=c, orig_len=x.size, freq=freq)
        start = meta.get("start_timestamp")
        if ds.startswith("m4_"):
            # the M4 .tsf files name series T<k>, the k-th series of the frequency (checked against
            # the long-M4 copies, which keep the M4 ids)
            sid = {"daily": "D", "hourly": "H", "weekly": "W", "monthly": "M"}[ds.split("_")[1]] + \
                meta.get("series_name")[1:]
            rec["m4_id"] = sid
            raw = info.loc[sid, "StartingDate"] if sid in info.index else None
            st = pd.to_datetime(raw, format="%d-%m-%y %H:%M", errors="coerce")
            if pd.isna(st):
                st = pd.to_datetime(raw, errors="coerce")
            elif st.year > 2018:
                st = st - pd.DateOffset(years=100)
            start, rec["source"] = st, "M4-info"
        else:
            start, rec["source"] = (pd.to_datetime(start, format="%Y-%m-%d %H-%M-%S", errors="coerce")
                                    if start else pd.NaT), "monash"
        if ds.startswith("m4_") and pd.notna(start):     # latest century that ends by 2018
            step = STEP.get(freq, freq)
            while pd.date_range(start, periods=c + 1, freq=step)[-1] > pd.Timestamp("2018-12-31"):
                start = start - pd.DateOffset(years=100)
        if pd.notna(start):
            step = STEP.get(freq, freq)
            idx = pd.date_range(start, periods=c + 1, freq=step)
            rec.update(start=start, end=idx[-1], first_test=idx[-1 - 29])
        break
    out.append(rec)
d = pd.DataFrame(out)
d.to_csv(args.out, index=False)
pd.set_option("display.width", 220)
g = d.groupby("dataset").agg(n=("problem", "size"), matched=("series", lambda s: s.notna().sum()),
                             dated=("end", lambda s: s.notna().sum()), end_min=("end", "min"), end_max=("end", "max"))
print(g.to_string())
print("matched", d.series.notna().sum(), "dated", d.end.notna().sum() if "end" in d else 0, "of", len(d))

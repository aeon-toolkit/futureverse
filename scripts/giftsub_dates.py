"""Calendar dates of the GIFT sub-daily series (series_source.build_giftsub keeps the end of each variate):
the time of the last point is start + (original length - 1) * freq; the first test origin is 29 steps
earlier. Writes problem, dataset, first_test, end.

    python scripts/giftsub_dates.py --out results/aeon-8585c7bf/giftsub_dates.csv
"""
import argparse, os, sys
from pathlib import Path
import numpy as np, pandas as pd, pyarrow as pa

sys.path.insert(0, str(Path(__file__).parent))
os.environ["WINDOW_BENCHMARK"] = "giftsub"
from series_source import GIFT_HOME, GIFTSUB_CONFIGS, problems  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()
want, rows = set(problems()), []
for cfg in GIFTSUB_CONFIGS:
    t = pa.ipc.open_stream(GIFT_HOME / cfg / "data-00000-of-00001.arrow").read_all()
    freq = t["freq"][0].as_py()
    for item, st, tg in zip(t["item_id"].to_pylist(), t["start"].to_pylist(), t["target"].to_pylist()):
        variates = tg if isinstance(tg[0], list) else [tg]
        for v, y in enumerate(variates):
            name = f"{cfg.split('/')[0]}__{freq}__{item}" + (f"_v{v}" if len(variates) > 1 else "")
            if name in want:
                idx = pd.date_range(pd.Timestamp(st), periods=len(y), freq=freq)
                rows.append(dict(problem=name, dataset=cfg.split("/")[0], end=idx[-1], first_test=idx[-30]))
d = pd.DataFrame(rows).sort_values("problem")
d.to_csv(args.out, index=False)
print(len(d), "of", len(want), "dated")
print(d.groupby("dataset").agg(n=("problem", "size"), end_min=("end", "min"), end_max=("end", "max")).to_string())

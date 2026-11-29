# The analog forecaster (2026-11-29)

An analog (k-nearest-window) forecaster, offered to aeon. The code is
`src/analogs`, its tests `tests/analogs`, and `scripts/analog_forecaster.py`
adds it to the M4 and LSSH-99 runs as the entry `Analog`. No results yet: the
runs are left to the owner of the data and the server.

## What the forecasters do

`AnalogForecaster` finds the k windows of an archive closest to the last
`window` values of the series, and forecasts the mean of the `horizon` values
that followed each.

- **Archive:** the series passed to `fit`, or a `database` of other series.
- **Search:** aeon's MASS (`MaskedMASS` in `_search.py`), with a mask of
  windows never to return and an extra distance added before the top k.
- **Window distance:** squared Euclidean, z-normalised by default
  (`normalize=True`). With several channels, the sum of the channels'
  distances, each times its `channel_weights` (default all 1).
- **Covariates** (`exog`, `database_exog`): their squared distance over the
  `horizon` values after each window, each covariate divided by its archive
  std, times its `exog_weights`, is added to the window distance.
- **Admissible windows:** only windows followed by `horizon` observed values.
  Matches in one series are more than `window // 2` positions apart (aeon's
  exclusion zone).
- **Flat windows:** with `normalize=True`, windows whose std in a target
  channel is `<= min_std` are masked out. If no window is left, the forecast
  raises a `ValueError`.
- **Rescaling:** with `normalize=True`: each continuation is put in units of
  its window's std around its window's mean, then mapped to the query's mean
  and std.
- **Blow-up warning:** with `normalize=True`: a `RuntimeWarning` when a
  continuation is 1000 or more of its window's stds from that window's mean (a
  nearly flat window). Raising `min_std` drops such windows.
- **`weights`:** `"uniform"` (default) is the plain mean of the k
  continuations. `"distance"` weights each by 1 / d, d the Euclidean distance
  of its match (window plus covariates), as scikit-learn's
  `KNeighborsRegressor(weights="distance")` and tsfknn's `cf = "weighted"`.
  Exact matches share the weight and the others get none.
- **Multi-step:** `series_to_series_forecast` gives up to `horizon` values from
  one search (MIMO). `predict` gives the single value `horizon` steps ahead,
  as aeon's forecasters do.
- **Band:** `fit_interval` on held-out forecasts, then `predict_interval`.
  The band is the central range of the k continuations, widened at each step
  ahead by a split-conformal margin of the held-out scores (conformalized
  quantile regression). The band ignores `weights`. One target channel only
  (an int `target`).
- `SampleAnalogForecaster` matches fixed-length samples cut from the archive
  (`make_samples`), with any aeon whole-series search, e.g. an approximate
  index. It is univariate and always z-normalised, and has no exclusion zone,
  no covariates and no band.

## The `Analog` entry

`scripts/analog_forecaster.py` patches `m_comp_experiments` at import (as
`scripts/drcif4.py` does): `_build_aeon_forecaster`, `FORECASTER_ALIASES` and
the numba warm-up set. Settings per series:

- `window` = the seasonal period m if m > 1, else 5, capped at n - h so the
  series holds one window and its continuation. tsfknn 0.7.1's default lags
  are 1:m for a seasonal series; otherwise the PACF-significant lags, or 1:5
  when none is. The PACF lags are not contiguous, so 1:5 is used.
- `k = 20`, the class default. Fewer come back when fewer windows are
  admissible.
- `weights="distance"`.
- `normalize=True`: z-normalised matching, as kNN-TSPI.
- `horizon = h`. The harness calls `series_to_series_forecast`, so all h values
  come from one search.
- The raw series and its period, as SCUM and AutoETS: `Analog` is not in
  `DESEASONALISED_AEON_FORECASTERS`, so `--deseasonalise` has no effect on it.
- No fallback: a series too short or too flat for one window is a failed fit
  (an error row), as for the other entries.

## Running it

First, on the pinned aeon (8585c7bf), whose private imports may differ:

```bash
source paper/env.sh && $PY -m pytest tests/analogs tests/test_analog_hook.py
```

M4, as `paper/run_m4.sh` (all 100,000 series), to
`<dir>/aeon/Analog/M4_Analog_Test.csv`:

```bash
PYTHONPATH=<aeon worktree> python scripts/analog_forecaster.py m4 \
    --datasets M4 --limit-per-type 0 --backends aeon --forecasters Analog \
    --resume --progress-every 10000 --n-jobs 32 --output-dir <dir>
```

LSSH-99 (30 one-step origins per series), as `paper/run_lssh99.sh`, to
`<dir>/Analog.csv`:

```bash
PYTHONPATH=<aeon worktree> python scripts/analog_forecaster.py aaltd \
    --forecasters Analog --n-jobs 32 --out <dir>
```

- After the mode, the arguments are those of `m_comp_experiments.py` or
  `aaltd_experiments.py`.
- Both harnesses use spawned workers, which import the script again, so the
  patch is in place in every worker.
- `--deseasonalise` can be passed (the paper's runs do); `Analog` still gets
  the raw series.
- `tests/conftest.py` sets `NUMBA_NUM_THREADS=1` before any test module is
  imported: `horizon.cli` sets it at import, and numba raises a
  `RuntimeError` if the variable changes after numba was imported.

## What was tested

Full suite (`pytest tests`), 2026-11-29, on Windows 11:

| Python | aeon | numpy | numba | pandas | passed | failed |
|---|---|---|---|---|---:|---:|
| 3.11.15 | 1.6.0 | 2.3.5 | 0.63.1 | 3.0.6 | 224 | 3 |
| 3.14.6 | 1.6.0 | 2.3.5 | 0.63.1 | 3.0.6 | 224 | 3 |
| 3.12.13 | main at e5609aac | 2.5.5 | 0.68.1 | 3.1.1 | 224 | 3 |

- The 3 failures fail on `main` before this branch too: the LSSH-99 table
  test (the cp1252 console cannot print Δ), `test_run_analyse_compare`
  (KeyError `'scope'`), `test_sweep_quick` (36 rows, 72 expected).
- `tests/analogs` (192 tests) passes everywhere, including aeon's estimator
  checks (`parametrize_with_checks`) with `weights="distance"`.
- `tests/test_analog_hook.py`: the window rule; `fit_forecaster` on a seasonal
  series, a short yearly-like series (n = 13, h = 6), a series where the n - h
  cap binds (n = 9, h = 6: window 3) and a one-step case gives h finite values,
  with the rule's window and k = 20; flat series ("no admissible window") and
  series with n <= h give error rows; `--deseasonalise` leaves the forecast
  unchanged; `Analog` is in the numba warm-up; the script puts `src/` on
  `sys.path` (with the editable install's entry removed); an end-to-end M4 run
  on three synthetic yearly series in two spawned workers.
- The `aaltd` mode was checked by reading the code only: on Windows,
  `aaltd_experiments.py` cannot run (SIGALRM, and the data path is hard-coded).
- Not tested on aeon 8585c7bf, the commit the paper's runs use: it is not on
  GitHub.

## The private aeon import

- `MaskedMASS` imports `_extract_top_k_from_dist_profile` from
  `aeon.similarity_search.subsequence._commons`, and its `_predict` copies the
  logic of aeon's `BaseDistanceProfileSearch._predict` (to apply the mask after
  aeon's optional inverse distance).
- Both work on aeon 1.6.0 and on main at e5609aac. A change to either in aeon
  could break it; the tests would show it.
- If aeon takes the forecaster, the mask could become a parameter of aeon's
  search, and the private import would go.

## What is left

- The M4 and LSSH-99 runs, on the owner's server and pinned aeon.
- Whether `Analog` joins the league tables (`paper/`) is the owner's call;
  this branch does not touch them.

## References

- A. R. S. Parmezan, V. M. A. Souza, G. E. A. P. A. Batista (2019).
  Evaluation of statistical and machine learning models for time series
  prediction: identifying the state-of-the-art and the best conditions for the
  use of each model. *Information Sciences* 484, 302–337. (kNN-TSPI.)
- F. Martínez, M. P. Frías, F. Charte, A. J. Rivera (2019). Time Series
  Forecasting with KNN in R: the tsfknn Package. *The R Journal* 11(2),
  229–242.
- A. Mueen, S. Zhong, Y. Zhu, M. Yeh, K. Kamgar, K. Viswanathan, C. K. Gupta,
  E. Keogh (2022). The Fastest Similarity Search Algorithm for Time Series
  Subsequences under Euclidean Distance (MASS).
  <https://www.cs.unm.edu/~mueen/FastestSimilaritySearch.html>
- C.-C. M. Yeh et al. (2016). Matrix Profile I: All Pairs Similarity Joins for
  Time Series: A Unifying View That Includes Motifs, Discords and Shapelets.
  *ICDM 2016*, 1317–1322.
- L. Delle Monache, F. A. Eckel, D. L. Rife, B. Nagarajan, K. Searight
  (2013). Probabilistic Weather Prediction with an Analog Ensemble. *Monthly
  Weather Review* 141(10), 3498–3516.
- Y. Romano, E. Patterson, E. J. Candès (2019). Conformalized Quantile
  Regression. *NeurIPS 2019*.
- K. Stankevičiūtė, A. M. Alaa, M. van der Schaar (2021). Conformal
  Time-series Forecasting. *NeurIPS 2021*.

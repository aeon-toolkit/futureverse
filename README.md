# Putting WIND in your SAIL

Code and results for *Putting WIND in your SAIL: combining estimation windows and statistical
forecasters for long time series*.

- **WIND** fits a statistical forecaster to nested windows ending at the forecast origin, and to
  the whole series. It forecasts with the median of those fits.
- **SAIL** combines the WIND forecasts of six forecasters: AutoARIMA, AutoCES, AutoETS, AutoTAR,
  DOTM and ARLongDiff. Each is weighted by its inverse in-sample relative MSE over its last 50
  residuals, raised to the power 4.

Everything here was run with aeon's forecasters at commit `8585c7bf`, which matches the
forecasting code of aeon 1.7.

## Contents

| path | what it holds |
| --- | --- |
| `paper/make_paper.sh` | Rebuilds every table and figure in the paper; see [Rebuilding the tables and figures](#rebuilding-the-tables-and-figures). |
| `paper/` | One generator per table or figure, plus `paper_collections.py`, which defines the series in each collection. |
| `results/aeon-8585c7bf/` | Per-series scores (relative MAE against the naive forecast, test origins 30–59) behind the paper's tables and figures, and nothing else: about 17 MB. |
| `MANIFEST-raw.csv` | The raw forecast stores some generators also read: each file's path relative to `$RESULTS`, size and SHA-256. |
| `scripts/` | Experiment runners (`run_*.sh`), forecasters, scorers and collection builders. |
| `data/` | The simulated series of Section 4 (`sim-series.npz`, `sim-break-series.npz`). |
| `gifteval/`, `equivalence/m4_score.py` | Collection building for GIFT-Eval sub-daily, and M4 data access and scoring. |

## Rebuilding the tables and figures

```bash
source env.sh     # sets $PY and $RESULTS, and puts aeon on PYTHONPATH
WIND_PAPER=out PY=$PY bash paper/make_paper.sh
```

This writes `out/tables/*.tex` and `out/figures/*.pdf`. Every table comes out byte-identical to
the paper, and the figures differ only in PDF metadata. Two tables are cut by hand and not generated: `wind_sail_compact.tex` (from `wind_sail.tex`) and
`sim_wind.tex` (from `sim.tex`).

| Section | Generator | Output |
| --- | --- | --- |
| 4 Simulation | `sim_results.py` | `sim`, `sim_break`, `figures/sim_windows` |
| 5 WIND | `make_tables.py` | `lssh_main`, `lssh_schemes`, `m4_main`, `m4_schemes` |
| | `make_wind_tables.py` | `wind_main`, `wind_other`, `wind_ablation`, `lssh_periods`, `m4_periods`, `lssh_windows` |
| | `avew_2x2_table.py`, `make_wind_tables2.py`, `alternatives_table.py`, `ar_table.py` | `avew_2x2`, `wind_diversity`, `alternatives`, `ar_methods` |
| | `scripts/plot_single_windows.py`, `make_figures.py` | `figures/single_windows`, `figures/memory_profile` |
| 6 SAIL | `wind_sail_table.py`, `sail_section_tables.py` | `wind_sail`, `sail_components`, `sail_deep`, `sail_fm` |
| | `cd_all.py` | `figures/cd_all_mae`, `figures/cd_all_rmse` (and `results/aeon-8585c7bf/cd_all_{mae,rmse}.csv`) |
| 7 Ablation | `sail_ablation_tables.py`, `sail_sensitivity.py` | `sail_level1`, `insample_bias`, `sail_sensitivity`, `sail_drop` |
| | `wind_when.py` (exploratory: when WIND helps SAIL; needs `cd_all.py` first) | `wind_when_terciles`, `wind_when_rules` |
| | `scripts/verify_wind_when.py`, `scripts/verify_wind_when_timing.py` (independent checks of Section 7.5: recomputes both tables and checks that the rules use only data before the first test origin) | prints OK/DIFF per table row |
| Appendix | `cd_wind_scum.py` | `figures/cd_wind_scum_*` |
| Supplement | `deep_long_input_table.py` (deep learners with the default and the longer input, 24 comparisons) | `deep_long_input` |

Most generators need only `results/`. A few also read raw files under `$RESULTS`, as listed in
`MANIFEST-raw.csv`:

- the per-window forecast and residual stores (`*-window-resid-8585c7bf`, 588 MB);
- the deep-learning and foundation-model forecasts (`*-deep`, `*-fm`);
- the statistical baselines of Section 6.1 (`*-baselines-8585c7bf/DHR.csv`) and SCUM on the whole series;
- the forecasts of WIND-SAIL, SAIL on the whole series and WIND-ARLongDiff behind the critical difference
  diagrams and the WIND selection rules (`cd-forecasts/`, from `scripts/run_cd_forecasts.sh`);
- the series themselves (`*-series.npz`) and their periods (`*-deep/periods.csv`);
- the LSSH-98 truth file (`lssh99-window-fitstats-8585c7bf/AutoETS.csv`).

These are too large for git and will be archived separately.

## Rerunning the experiments

The forecasts are produced by the runners in `scripts/`. Results are written under `$RESULTS`,
and every run is resumable.

| Experiment | Command |
| --- | --- |
| WIND on LSSH-98, long M4, GIFT-Eval and fev-bench (forecasts and residuals for every window and origin) | `scripts/lssh99_window.py --benchmark {lssh99,m4long,giftsub,fevsub} --deseasonalise`; see `run_window_resid.sh`, `run_giftsub_window.sh`, `run_fevsub_window.sh` and `run_arlong_window.sh` |
| Scoring and combination rules | `scripts/lssh99_window_score.py`, `scripts/window_resid.py` |
| M4 with the M4 horizons | `scripts/m4_window.py` |
| SAIL, and its sensitivity and leave-one-out ablation | `scripts/stew_train.py`; `run_sail_sensitivity.sh` |
| Statistical baselines (MSTL-ETS, DHR, Prophet, AutoMFLES) | `scripts/stats_baselines.py`; DHR with unique Fourier frequencies: `run_dhr_rerun.sh` |
| ARLongDiff with the M4 horizons | `run_m4_arlongdiff.sh` |
| SAIL forecasts for the critical difference diagrams, and WIND-SAIL and SAIL at all 60 origins for the WIND selection rules | `run_cd_forecasts.sh` (`stew_train.py --save-forecasts`, `sail_all_origins.py`) |
| Deep learners, trained once per series at origin 30 | `scripts/deep_onestep.py --fit-once`; `run_deep_fit1.sh` |
| Deep learners refitted at every origin (the check in Section 6.2) | `run_deep_refit30.sh` |
| Deep learners with a longer input (two weeks for a daily cycle; Section 6.2) | `deep_onestep.py --fit-once --long-input`; `run_deep_fit1_long.sh` |
| Foundation models | `scripts/fm_m4long.py`, `scripts/fm_extra.py`; `run_fm_*.sh` |
| Simulation | `scripts/simulate_series.py`, then `lssh99_window.py --benchmark sim`; `run_sim_window.sh` |
| Collections | `scripts/series_source.py` (LSSH-98, long M4, fev-bench); `gifteval/` (GIFT-Eval) |

Test origins are the last 30 of 60: origins 30–59, at cut `n - 60 + origin`. The first 30
origins are used only for validation.

## Prerequisites

- **aeon `8585c7bf`.** The runners expect a clean checkout of this commit at `$AEON`, and
  `env.sh` checks for it. The commit is not yet on GitHub.
- **ARLongDiff and AutoTAR.** These come from aeon development branches that
  `scripts/m_comp_experiments.py` loads alongside it: set `AEON_AR` (Burg and the AR recursion,
  aeon commit `4ee6b1401`) and `AEON_4THETA` (4Theta, commit `7ff22023f`) to checkouts of those
  commits. `scripts/run_sarima_window.sh` needs `AEON_REPO`, an aeon clone.
- **Python packages.** The deep learners use `neuralforecast` 3.3.1. The foundation models use
  their own packages; see the `fm_*.py` scripts.

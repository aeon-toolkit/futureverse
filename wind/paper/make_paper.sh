#!/usr/bin/env bash
# Rebuild every table and figure of "Putting WIND in your SAIL" from the stored results.
#
#   source env.sh                      # $PY, $RESULTS (raw forecast stores), aeon on PYTHONPATH
#   WIND_PAPER=out bash paper/make_paper.sh
#
# Writes $WIND_PAPER/tables/*.tex and $WIND_PAPER/figures/*.pdf (default ~/Papers/ijf-wind, the paper itself).
# Inputs: results/aeon-8585c7bf (committed per-series scores) and $RESULTS (raw forecast stores; see
# MANIFEST-raw.csv). Each generator is independent; a failure is reported and the others still run.
set -u
cd "$(dirname "$0")/.."
: "${PY:=python}"
export WIND_PAPER="${WIND_PAPER:-$HOME/Papers/ijf-wind}" MPLBACKEND=Agg
mkdir -p "$WIND_PAPER/tables" "$WIND_PAPER/figures"
fail=0
run() { echo "== $*"; "$PY" "$@" || { echo "FAILED: $*"; fail=1; }; }

# Section 4: simulation
run paper/sim_results.py                                  # sim.tex, sim_break.tex, figures/sim_windows.pdf
# Section 5: WIND
run paper/run_funcs.py make_tables lssh_main lssh_schemes m4_main m4_schemes
run paper/run_funcs.py make_wind_tables main_tables ablation_table periods_table fixed_windows_table m4_periods_table
                                                          # wind_main, wind_other, wind_ablation, lssh_periods, lssh_windows, m4_periods
run paper/avew_2x2_table.py                               # avew_2x2.tex
run paper/run_funcs.py make_wind_tables2 diversity_table  # wind_diversity.tex
run paper/alternatives_table.py                           # alternatives.tex
run paper/ar_table.py                                     # ar_methods.tex
run scripts/plot_single_windows.py --paper --out "$WIND_PAPER/figures"   # single_windows.pdf
run paper/run_funcs.py make_figures memory_profile        # figures/memory_profile.pdf
# Section 6: SAIL
run paper/wind_sail_table.py                              # wind_sail.tex (wind_sail_compact.tex is a hand-cut subset)
run paper/sail_section_tables.py                          # sail_components, sail_deep, sail_fm
# Section 7 and appendix
run paper/sail_ablation_tables.py                         # sail_level1, insample_bias
run paper/sail_sensitivity.py                             # sail_sensitivity, sail_drop
run paper/deep_long_input_table.py                        # deep_long_input.tex (supplementary)
run paper/cd_all.py                                       # cd_all_{mae,rmse}.pdf (needs scripts/run_cd_forecasts.sh)
run paper/wind_when.py                                    # wind_when_{terciles,rules}.tex (needs cd_all.py, scripts/sail_all_origins.py)
run paper/cd_wind_scum.py --out "$WIND_PAPER/figures"     # cd_wind_scum_{lssh99,m4long}.pdf
exit $fail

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
CMP=results/aeon-8585c7bf/lssh98-comparison-inputs
fail=0
run() { echo "== $*"; "$PY" "$@" || { echo "FAILED: $*"; fail=1; }; }

# Section 4: simulation
run paper/sim_results.py                                  # sim.tex, sim_break.tex, figures/sim_windows.pdf
# Section 5: WIND
run paper/make_tables.py                                  # lssh_main, lssh_schemes, m4_main, m4_schemes
run paper/make_wind_tables.py                             # wind_main, wind_other, wind_ablation, lssh/m4_periods, lssh_windows
run paper/avew_2x2_table.py                               # avew_2x2.tex
run paper/make_wind_tables2.py --chronos $CMP/chronos2_rel.csv   # wind_diversity.tex
run paper/alternatives_table.py                           # alternatives.tex
run paper/ar_table.py                                     # ar_methods.tex
run scripts/plot_single_windows.py --paper --out "$WIND_PAPER/figures"   # single_windows.pdf
# Section 6: SAIL
run paper/wind_sail_table.py                              # wind_sail.tex (wind_sail_compact.tex is a hand-cut subset)
run paper/sail_section_tables.py                          # sail_components, sail_deep, sail_fm
# Section 7: ablation
run paper/sail_ablation_tables.py                         # sail_level1, insample_bias
run paper/sail_sensitivity.py                             # sail_sensitivity, sail_drop
# Appendix
run paper/cd_comparison.py --scratch $CMP --out "$WIND_PAPER/figures/cd_lssh98.pdf" --table "$WIND_PAPER/tables/wind_ml.tex"
run paper/cd_wind_scum.py --out "$WIND_PAPER/figures"     # cd_wind_scum_{lssh99,m4long}.pdf
run paper/m4_scum_official.py                             # figures/m4_scum_scatter_ours.pdf
run paper/make_figures.py                                 # figures/memory_profile.pdf
exit $fail

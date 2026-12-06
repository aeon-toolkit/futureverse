#!/bin/bash
# As run_m4_761_lssh_periods.sh, for the appendix forecasters (AutoCES, DOTM, Theta, CES), so the appendix
# table's multi-step columns also use the one-step seasonal periods. Then rescore and rebuild the tables.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
OUT=$RESULTS/m4-761-lsshperiods-8585c7bf
$PY scripts/m4_window.py --deseasonalise --forecasters AutoCES DOTM Theta CES --period daily=7 weekly=52 \
    --ids $RESULTS/m4-761-dw-ids.txt --splits test --min-length 1 --n-jobs ${N_JOBS:-24} --out $OUT && echo "OTHER DONE $(date)"
FORECASTERS="AutoCES DOTM Theta CES" $PY -W ignore paper/m4_761_lssh_periods.py && $PY -W ignore paper/make_wind_tables.py | grep wind_other && echo "OTHER SCORED $(date)"

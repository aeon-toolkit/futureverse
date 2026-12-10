#!/bin/bash
# ARLongDiff with the M4 horizons (one origin, standard M4 protocol) on the M4 series with >= 500 training
# points, default window grid, as the other SAIL members in run_m4_stew.sh; scored on the paper's 423 long series.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
$PY -W ignore scripts/m4_window.py --deseasonalise --forecasters ARLongDiff --min-length 500 --n-jobs ${J:-8} \
    --out $RESULTS/m4-window-stew-8585c7bf && echo "M4 ARLONGDIFF DONE $(date)"
# Daily and weekly series of the 761 with the one-step (LSSH) seasonal periods, as run_m4_761_lssh_periods.sh
$PY -W ignore scripts/m4_window.py --deseasonalise --forecasters ARLongDiff --period daily=7 weekly=52 \
    --ids $RESULTS/m4-761-dw-ids.txt --splits test --min-length 1 --n-jobs ${J:-8} \
    --out $RESULTS/m4-761-lsshperiods-8585c7bf && echo "M4 761 ARLONGDIFF DONE $(date)"

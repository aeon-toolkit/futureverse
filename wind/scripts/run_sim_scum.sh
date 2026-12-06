#!/bin/bash
# SCUM on the simulated series (separate directory so it does not wait behind SETAR)
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
W="0 50 100 200 300 500 750 1000 1500 2000 3000 5000 7500"
$PY scripts/lssh99_window.py --benchmark sim --deseasonalise --forecasters SCUM \
    --windows $W --n-jobs ${N_JOBS:-16} --out $RESULTS/sim-window-scum-8585c7bf && echo "SIM SCUM DONE $(date)"
$PY scripts/lssh99_window_score.py --benchmark sim --results $RESULTS/sim-window-scum-8585c7bf \
    --out results/aeon-8585c7bf/sim-window-scum && echo "SIM SCUM SCORED $(date)"

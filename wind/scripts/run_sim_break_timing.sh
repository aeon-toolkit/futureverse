#!/bin/bash
# Break timing: break 100, 300, 600 or 1,000 points before the first test origin (the main break
# scenario has 370). AutoARIMA and AutoETS, same grid and protocol as the other simulations.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export SIM_SERIES=$RESULTS/sim-break-series.npz
W="0 50 100 200 300 500 750 1000 1500 2000 3000 5000 7500"
$PY scripts/lssh99_window.py --benchmark sim --deseasonalise --forecasters AutoARIMA AutoETS \
    --windows $W --n-jobs ${N_JOBS:-24} --out $RESULTS/sim-break-window-8585c7bf && echo "SIM BREAK DONE $(date)"
$PY scripts/lssh99_window_score.py --benchmark sim --results $RESULTS/sim-break-window-8585c7bf \
    --out results/aeon-8585c7bf/sim-break-window && echo "SIM BREAK SCORED $(date)"

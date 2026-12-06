#!/bin/bash
# Simulated series: AutoTAR, SETAR and SCUM with the window grid (as run_sim_window.sh for AutoARIMA/AutoETS).
# Results kept; whether they go in the paper is undecided.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
W="0 50 100 200 300 500 750 1000 1500 2000 3000 5000 7500"
$PY scripts/lssh99_window.py --benchmark sim --deseasonalise --forecasters AutoTAR SETAR SCUM \
    --windows $W --n-jobs ${N_JOBS:-32} --out $RESULTS/sim-window-8585c7bf && echo "SIM MORE DONE $(date)"
$PY scripts/lssh99_window_score.py --benchmark sim --results $RESULTS/sim-window-8585c7bf \
    --out results/aeon-8585c7bf/sim-window && echo "SIM MORE SCORED $(date)"

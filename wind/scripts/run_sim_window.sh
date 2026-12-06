#!/bin/bash
# Window experiment on simulated series (simulate_series.py: stable, break,
# drift, seasonal_stable, seasonal_drift; 40 x 2,000 points), AutoARIMA and
# AutoETS, same grid and protocol as LSSH-99. Queued after the M4 STEW window
# runs because the machine is busy. Expected ~10 CPU-h. aeon 8585c7bf.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
until grep -q "M4 STEW WINDOWS DONE" scripts/run_m4_stew.log 2>/dev/null; do sleep 300; done
W="0 50 100 200 300 500 750 1000 1500 2000 3000 5000 7500"
$PY scripts/lssh99_window.py --benchmark sim --deseasonalise --forecasters AutoARIMA AutoETS \
    --windows $W --n-jobs 12 --out $RESULTS/sim-window-8585c7bf && echo "SIM WINDOWS DONE $(date)"
$PY scripts/lssh99_window_score.py --benchmark sim --results $RESULTS/sim-window-8585c7bf \
    --out results/aeon-8585c7bf/sim-window && echo "SIM SCORED $(date)"

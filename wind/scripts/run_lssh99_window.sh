#!/bin/bash
# LSSH-99 training-window experiment: AutoARIMA, AutoETS, ARIMA, ETS fitted to the
# last w points (or the whole series) at the last 60 origins, aeon 8585c7bf.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
$PY scripts/lssh99_window.py --deseasonalise --forecasters AutoARIMA AutoETS ARIMA ETS \
    --windows 0 50 100 200 300 500 750 1000 1500 2000 3000 5000 7500 --n-jobs 32 \
    --out $RESULTS/lssh99-window-8585c7bf && echo "LSSH99 WINDOW DONE $(date)"

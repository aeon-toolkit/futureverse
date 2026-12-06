#!/bin/bash
# M4 training-window experiment on series with >= 500 training points,
# AutoARIMA, AutoETS, ARIMA, ETS, aeon 8585c7bf.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
$PY scripts/m4_window.py --deseasonalise --forecasters AutoARIMA AutoETS ARIMA ETS \
    --min-length 500 --n-jobs 32 --out $RESULTS/m4-window-8585c7bf \
    && echo "M4 WINDOW DONE $(date)"

#!/bin/bash
# Long M4 series in the LSSH-99 protocol (60 one-step origins: 30 validation,
# 30 test): AutoARIMA, AutoETS, ARIMA, ETS fitted to the last w points (or the
# whole series), aeon 8585c7bf. Series: scripts/series_source.py build
# --min-length 1000 --daily-sample 300 (761 series).
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
$PY scripts/lssh99_window.py --benchmark m4long --deseasonalise \
    --forecasters AutoARIMA AutoETS ARIMA ETS \
    --windows 0 50 100 200 300 500 750 1000 1500 2000 3000 5000 7500 --n-jobs 32 \
    --out $RESULTS/m4long-window-8585c7bf && echo "M4LONG WINDOW DONE $(date)"

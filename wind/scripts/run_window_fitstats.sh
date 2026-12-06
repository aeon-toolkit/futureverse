#!/bin/bash
# Rerun the LSSH-99 and M4 window experiments recording in-sample fit scores
# (for weighting window forecasts), aeon 8585c7bf.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
F="AutoARIMA AutoETS ARIMA ETS"
$PY scripts/lssh99_window.py --deseasonalise --forecasters $F \
    --windows 0 50 100 200 300 500 750 1000 1500 2000 3000 5000 7500 --n-jobs 32 \
    --out $RESULTS/lssh99-window-fitstats-8585c7bf && echo "LSSH99 FITSTATS DONE $(date)"
$PY scripts/m4_window.py --deseasonalise --forecasters $F --min-length 500 --n-jobs 32 \
    --out $RESULTS/m4-window-fitstats-8585c7bf && echo "M4 FITSTATS DONE $(date)"

#!/bin/bash
# TVPDiff (TVP on first differences, 100 lags) for STEW on M4, aeon 8585c7bf:
# 1. whole series, holdout (val) and test, all 100,000 series;
# 2. training windows (default grid) on the 5,070 series with >= 500 points.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
$PY scripts/m4_window.py --deseasonalise --forecasters TVPDiff --windows 0 --min-length 0 \
    --n-jobs 32 --out $RESULTS/m4-holdout-8585c7bf && echo "M4 TVPDIFF HOLDOUT DONE $(date)"
$PY scripts/m4_window.py --deseasonalise --forecasters TVPDiff --min-length 500 \
    --n-jobs 32 --out $RESULTS/m4-window-tvpdiff-8585c7bf && echo "M4 TVPDIFF WINDOWS DONE $(date)"

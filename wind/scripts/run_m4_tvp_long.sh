#!/bin/bash
# Exploratory: TVP on the 5,070 M4 series with >= 500 points, training windows
# 50 ... 2,000 only (holdout and test). The whole-series fit is left out: it would
# add ~55 CPU-h (fit time ~ n^1.9); the windows are ~43 CPU-h. Starts after the
# other M4 STEW runs (run_m4_stew.sh). aeon 8585c7bf.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
until grep -q "M4 STEW WINDOWS DONE" scripts/run_m4_stew.log 2>/dev/null; do sleep 300; done
echo "TVP M4 START $(date)"
$PY scripts/m4_window.py --deseasonalise --forecasters TVP --min-length 500 \
    --windows 50 100 200 300 500 750 1000 1500 2000 --n-jobs 12 \
    --out $RESULTS/m4-window-tvp-8585c7bf && echo "M4 TVP WINDOWS DONE $(date)"

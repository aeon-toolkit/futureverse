#!/bin/bash
# Runs for STEW on M4 (aeon 8585c7bf), queued after the M4 holdout run:
# 1. AutoTAR whole series, holdout (val) and test, all 100,000 series.
# 2. Training windows (default grid) on the 5,070 series with >= 500 points for
#    the members not yet windowed on M4: AutoCES, CES, DOTM, Theta, AutoTAR, SETAR.
#    AutoARIMA and AutoETS windows exist in m4-window-8585c7bf. Short series are
#    not windowed. TVP is not included (whole-series holdout ~110 CPU-h).
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
until grep -q finished $RESULTS/m4-holdout-8585c7bf/run.log 2>/dev/null; do sleep 300; done
$PY scripts/m4_window.py --deseasonalise --forecasters AutoTAR --windows 0 --min-length 0 \
    --n-jobs 12 --out $RESULTS/m4-holdout-8585c7bf && echo "M4 AUTOTAR HOLDOUT DONE $(date)"
$PY scripts/m4_window.py --deseasonalise --forecasters Theta CES AutoCES DOTM AutoTAR SETAR \
    --min-length 500 --n-jobs 12 --out $RESULTS/m4-window-stew-8585c7bf && echo "M4 STEW WINDOWS DONE $(date)"

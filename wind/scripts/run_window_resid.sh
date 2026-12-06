#!/bin/bash
# Window runs with in-sample residuals stored (<forecaster>.resid.f32) for every STEW
# member, for level-2 weights from training-fit statistics (aeon 8585c7bf).
# Forecasts are the same as the earlier window runs (checked to 1e-14); new: residuals
# for AutoTAR, Theta, SETAR, TVP (Kalman one-step errors) and TVPDiff, and the
# residual store for all. TVP keeps its 2,000-point window cap; not run on m4long.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
W="0 50 100 200 300 500 750 1000 1500 2000 3000 5000 7500"
M="Theta CES AutoCES DOTM AutoTAR TVPDiff AutoARIMA AutoETS SETAR"
$PY scripts/lssh99_window.py --deseasonalise --forecasters $M --windows $W --n-jobs 48 \
    --out $RESULTS/lssh99-window-resid-8585c7bf && echo "LSSH RESID DONE $(date)"
$PY scripts/lssh99_window.py --benchmark m4long --deseasonalise --forecasters $M --windows $W \
    --n-jobs 48 --out $RESULTS/m4long-window-resid-8585c7bf && echo "M4LONG RESID DONE $(date)"
$PY scripts/lssh99_window.py --deseasonalise --forecasters TVP \
    --windows 50 100 200 300 500 750 1000 1500 2000 --n-jobs 48 \
    --out $RESULTS/lssh99-window-resid-8585c7bf && echo "LSSH TVP RESID DONE $(date)"

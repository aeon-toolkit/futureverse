#!/bin/bash
# GIFT-Eval electricity/D (338 series, 602-1461 days; series_source build-elecd): the
# window runs with residual store for the 10 STEW members plus SCUM, LSSH-99 protocol
# (60 one-step origins), aeon 8585c7bf. Windows at least as long as the history are
# skipped, so the grid stops at 1000 here.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
W="0 50 100 200 300 500 750 1000"
M="Theta CES AutoCES DOTM AutoTAR TVPDiff TVP AutoARIMA AutoETS SETAR SCUM"
$PY scripts/lssh99_window.py --benchmark elecd --deseasonalise --forecasters $M --windows $W \
    --n-jobs 56 --out $RESULTS/elecd-window-resid-8585c7bf && echo "ELECD DONE $(date)"

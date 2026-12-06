#!/bin/bash
# Long sub-daily GIFT-Eval series not in LSSH-99 or M4 (116 series, 16 configurations;
# series_source build-giftsub): window runs with residual store for the 10 STEW members
# plus SCUM, LSSH-99 protocol (60 one-step origins), aeon 8585c7bf; then MSTL-SCUM.
# TVP keeps its 2,000-point window cap (no whole-series fit), as on LSSH-99.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
W="0 50 100 200 300 500 750 1000 1500 2000 3000 5000 7500"
M="Theta CES AutoCES DOTM AutoTAR TVPDiff AutoARIMA AutoETS SETAR SCUM"
OUT=$RESULTS/giftsub-window-resid-8585c7bf
$PY scripts/lssh99_window.py --benchmark giftsub --deseasonalise --forecasters $M --windows $W \
    --n-jobs 56 --out $OUT && echo "GIFTSUB MAIN DONE $(date)"
$PY -W ignore scripts/mstl_scum.py --benchmark giftsub --version 2 --n-jobs 56 \
    --out $RESULTS/giftsub-mstl-scum-v2-8585c7bf && echo "GIFTSUB MSTL DONE $(date)"
$PY scripts/lssh99_window.py --benchmark giftsub --deseasonalise --forecasters TVP \
    --windows 50 100 200 300 500 750 1000 1500 2000 --n-jobs 56 --out $OUT && echo "GIFTSUB TVP DONE $(date)"
echo "RUN FINISHED $(date)"

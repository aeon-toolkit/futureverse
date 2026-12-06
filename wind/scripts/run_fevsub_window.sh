#!/bin/bash
# Long sub-daily fev-bench series (64 series, 13 datasets; series_source build-fevsub): window
# runs with residual store for the 7 SAIL members plus CES, Theta and SCUM (SETAR, TVP and TVPDiff
# dropped from SAIL), LSSH-99 protocol (60 one-step origins), aeon 8585c7bf (+ Burg from ajb/ar
# for ARLong).
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
J=${J:-40}
W="0 50 100 200 300 500 750 1000 1500 2000 3000 5000 7500"
OUT=$RESULTS/fevsub-window-resid-8585c7bf
$PY scripts/lssh99_window.py --benchmark fevsub --deseasonalise --windows $W --n-jobs $J --out $OUT \
    --forecasters AutoARIMA AutoETS AutoCES AutoTAR DOTM ARLong ARLongDiff CES Theta SCUM \
    && echo "FEVSUB MAIN DONE $(date)"
echo "RUN FINISHED $(date)"

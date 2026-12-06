#!/bin/bash
# Long-lag AR members (ARLong on levels, ARLongDiff on first differences; Burg, AIC, max lag
# min(400, n/3); not deseasonalised) into the residual stores, aeon 8585c7bf plus Burg from
# branch ajb/ar 4ee6b1401. Run beside the GIFT sub-daily run, so few workers.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
J=${J:-8}
W="0 50 100 200 300 500 750 1000 1500 2000 3000 5000 7500"
M="ARLong ARLongDiff"
$PY scripts/lssh99_window.py --deseasonalise --forecasters $M --windows $W --n-jobs $J \
    --out $RESULTS/lssh99-window-resid-8585c7bf && echo "LSSH ARLONG DONE $(date)"
$PY scripts/lssh99_window.py --benchmark m4long --deseasonalise --forecasters $M --windows $W \
    --n-jobs $J --out $RESULTS/m4long-window-resid-8585c7bf && echo "M4LONG ARLONG DONE $(date)"
$PY scripts/lssh99_window.py --benchmark elecd --deseasonalise --forecasters $M \
    --windows 0 50 100 200 300 500 750 1000 --n-jobs $J \
    --out $RESULTS/elecd-window-resid-8585c7bf && echo "ELECD ARLONG DONE $(date)"
echo "RUN FINISHED $(date)"

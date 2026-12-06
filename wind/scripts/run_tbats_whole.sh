#!/bin/bash
# statsforecast AutoTBATS, the rest: long M4 (windows to 2,000 and the whole series), then the
# whole-series fit (window 0) on LSSH, fev sub-daily and GIFT sub-daily. Test origins 30-59; resumes.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
J=${J:-16}
$PY -W ignore scripts/lssh99_window.py --benchmark m4long --forecasters TBATS --windows 0 50 100 200 300 500 750 1000 1500 2000 \
    --first-origin 30 --n-jobs $J --out $RESULTS/m4long-window-resid-8585c7bf && echo "m4long TBATS DONE $(date)"
for b in lssh99 fevsub giftsub; do
    $PY -W ignore scripts/lssh99_window.py --benchmark $b --forecasters TBATS --windows 0 \
        --first-origin 30 --n-jobs $J --out $RESULTS/$b-window-resid-8585c7bf && echo "$b TBATS whole DONE $(date)"
done
echo "RUN FINISHED $(date)"

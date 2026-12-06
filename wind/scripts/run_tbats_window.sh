#!/bin/bash
# statsforecast AutoTBATS as a WIND member (lssh99_window.py "TBATS": periods m and 7 m for a daily
# cycle, raw series), test origins 30-59 only (SAIL needs no validation origins), windows capped at
# 2,000 and no whole-series fit (as TVP: ~65 s per 2,000-point fit), into the residual stores.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
J=${J:-16}
W="50 100 200 300 500 750 1000 1500 2000"
for b in lssh99 giftsub fevsub; do
    $PY -W ignore scripts/lssh99_window.py --benchmark $b --forecasters TBATS --windows $W \
        --first-origin 30 --n-jobs $J --out $RESULTS/$b-window-resid-8585c7bf && echo "$b TBATS DONE $(date)"
done
echo "RUN FINISHED $(date)"

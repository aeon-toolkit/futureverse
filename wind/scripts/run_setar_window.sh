#!/bin/bash
# Window experiment for SETAR on LSSH-99 (same grid and protocol as the other
# statistical forecasters, deseasonalised), queued after the M4 holdout run so the
# two do not compete for cores. aeon 8585c7bf.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
until grep -q finished $RESULTS/m4-holdout-8585c7bf/run.log 2>/dev/null; do sleep 300; done
W="0 50 100 200 300 500 750 1000 1500 2000 3000 5000 7500"
$PY scripts/lssh99_window.py --deseasonalise --forecasters SETAR \
    --windows $W --n-jobs 24 --out $RESULTS/lssh99-window-setar-8585c7bf && echo "SETAR WINDOWS DONE $(date)"

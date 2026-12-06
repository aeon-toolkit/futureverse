#!/bin/bash
# SETAR on the long M4 series under the LSSH-99 (one-step) protocol, all windows:
# completes AutoTAR/SETAR for the WIND paper (LSSH-99 and M4 multi-step already run).
# Same settings as run_setar_window.sh (LSSH-99) and run_m4long_window.sh.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
$PY scripts/lssh99_window.py --benchmark m4long --deseasonalise --forecasters SETAR \
    --windows 0 50 100 200 300 500 750 1000 1500 2000 3000 5000 7500 --n-jobs ${N_JOBS:-56} \
    --out $RESULTS/m4long-window-setar-8585c7bf && echo "M4LONG SETAR WINDOW DONE $(date)"
$PY scripts/lssh99_window_score.py --benchmark m4long --results $RESULTS/m4long-window-setar-8585c7bf \
    --out results/aeon-8585c7bf/m4long-window-setar && echo "M4LONG SETAR SCORED $(date)"

#!/bin/bash
# AveW15 (Pesaran & Pick expanding application, W_min = 15) with m = 50 windows: "more windows" check.
# Queued after the M4 ML job (pid 1609199), which is lowest priority but already running. LSSH-99.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
while kill -0 1609199 2>/dev/null; do sleep 300; done
echo "START $(date)"; uptime
$PY -W ignore scripts/avew_window.py --benchmark lssh99 --forecasters SCUM AutoETS AutoARIMA --min-window 15 --m 50 \
    --n-jobs ${N_JOBS:-56} --out $RESULTS/lssh99-alternatives-8585c7bf/avew15-m50 && echo "AVEW15 M50 DONE $(date)"
echo "RUN FINISHED $(date)"

#!/bin/bash
# Window experiment for TVP on LSSH-99, windows up to 2,000 points only (fit cost
# grows ~ n^1.9; the longer windows and the whole series are the expensive part,
# estimated ~33 CPU-h for these). Starts after the SETAR window run and not
# before 19:00. Does not wait for the GIFT-Eval SCUM run. aeon 8585c7bf.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
until grep -q "SETAR WINDOWS DONE" scripts/run_setar_window.log 2>/dev/null && [ "$(date +%H)" -ge 19 -o "$(date +%H)" -lt 8 ]; do sleep 300; done
echo "TVP START $(date)"
$PY scripts/lssh99_window.py --deseasonalise --forecasters TVP \
    --windows 50 100 200 300 500 750 1000 1500 2000 --n-jobs 24 \
    --out $RESULTS/lssh99-window-tvp-8585c7bf && echo "TVP WINDOWS DONE $(date)"

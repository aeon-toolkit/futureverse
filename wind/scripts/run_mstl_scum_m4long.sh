#!/bin/bash
# SCUM / WIND-SCUM on MSTL-deseasonalised long M4 series (m4long, 761; MSTL periods for hourly and daily only).
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
$PY -W ignore scripts/mstl_scum.py --benchmark m4long --version 2 --n-jobs ${N_JOBS:-8} --out $RESULTS/m4long-mstl-scum-v2-8585c7bf && echo "MSTL DONE $(date)"
echo "RUN FINISHED $(date)"

#!/bin/bash
# SCUM / WIND-SCUM on MSTL-deseasonalised LSSH-99 series (multiple seasonal periods); aeon 8585c7bf.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
$PY -W ignore scripts/mstl_scum.py --version 2 --n-jobs 16 --out $RESULTS/lssh99-mstl-scum-v2-8585c7bf && echo "MSTL DONE $(date)"
echo "RUN FINISHED $(date)"

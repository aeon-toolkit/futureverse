#!/bin/bash
# Bagged.BLD.MBB.ETS (Bergmeir et al. 2016) on LSSH-99 test origins, then sim; aeon 8585c7bf.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
$PY scripts/bagged_ets.py --deseasonalise --n-jobs 16 \
    --out $RESULTS/lssh99-alternatives-8585c7bf/bagged_ets && echo "BAGGED DONE $(date)"
$PY scripts/bagged_ets.py --benchmark sim --deseasonalise --n-jobs 16 \
    --out $RESULTS/sim-alternatives-8585c7bf/bagged_ets && echo "BAGGED SIM DONE $(date)"
echo "RUN FINISHED $(date)"

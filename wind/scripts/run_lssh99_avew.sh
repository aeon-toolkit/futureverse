#!/bin/bash
# AveW (Pesaran and Pick 2011) on LSSH-99: AutoARIMA, AutoETS, SCUM; aeon 8585c7bf, as the window runs.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
$PY scripts/avew_window.py --deseasonalise --forecasters AutoARIMA AutoETS SCUM --n-jobs 32 \
    --out $RESULTS/lssh99-alternatives-8585c7bf/avew && echo "AVEW DONE $(date)"
# then the simulated series (scripts/simulate_series.py), same forecasters
$PY scripts/avew_window.py --benchmark sim --deseasonalise --forecasters AutoARIMA AutoETS SCUM --n-jobs 32 \
    --out $RESULTS/sim-alternatives-8585c7bf/avew && echo "AVEW SIM DONE $(date)"
echo "RUN FINISHED $(date)"

#!/bin/bash
# Second stage (queued 2026-11-24, user travelling): long M4 extensions (AveW first), then
# Pesaran-Timmermann faithful for SCUM on LSSH-99 if the machine is free; the M4 ML job waits for this.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
while ! grep -qE "ALT QUEUE DONE" scripts/run_alternatives_queue.log; do sleep 120; done
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
R=$RESULTS
$PY scripts/avew_window.py --benchmark m4long --deseasonalise --forecasters AutoARIMA AutoETS SCUM --n-jobs 48 \
    --out $R/m4long-alternatives-8585c7bf/avew && echo "M4LONG AVEW DONE $(date)"
# bagged ETS dropped (2026-11-24): designed for short series; not suited to one-step on long series
$PY scripts/sl_window.py --benchmark m4long --deseasonalise --forecasters AutoARIMA AutoETS SCUM --n-jobs 48 \
    --out $R/m4long-alternatives-8585c7bf/superlearner && echo "M4LONG SL DONE $(date)"
$PY scripts/avew_window.py --benchmark m4long --min-window 15 --deseasonalise --forecasters AutoARIMA AutoETS SCUM --n-jobs 48 \
    --out $R/m4long-alternatives-8585c7bf/avew15 && echo "M4LONG AVEW15 DONE $(date)"
# if the machine is free: faithful Pesaran-Timmermann for SCUM (about 40 h)
$PY scripts/pt_window.py --deseasonalise --forecasters SCUM --n-jobs 48 \
    --out $R/lssh99-alternatives-8585c7bf/pt && echo "PT SCUM DONE $(date)"
echo "ALT QUEUE2 DONE $(date)"

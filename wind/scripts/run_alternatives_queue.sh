#!/bin/bash
# Published-method comparisons, in order, after AveW and bagged ETS finish:
# 1. AveW with Pesaran and Pick's absolute minimum window (15), 2. Pesaran-Timmermann (fixed start
# dates, omega~ = 25%), 3. super learner library (Petersen et al.; inner loop 5% of the series).
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
while ! grep -qE "RUN FINISHED" scripts/run_lssh99_avew.log; do sleep 120; done
while ! grep -qE "RUN FINISHED" scripts/run_bagged_ets.log; do sleep 120; done
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
R=$RESULTS
$PY scripts/avew_window.py --min-window 15 --deseasonalise --forecasters AutoARIMA AutoETS SCUM --n-jobs 48 \
    --out $R/lssh99-alternatives-8585c7bf/avew15 && echo "AVEW15 DONE $(date)"
$PY scripts/avew_window.py --benchmark sim --min-window 15 --deseasonalise --forecasters AutoARIMA AutoETS SCUM --n-jobs 48 \
    --out $R/sim-alternatives-8585c7bf/avew15 && echo "AVEW15 SIM DONE $(date)"
$PY scripts/pt_window.py --deseasonalise --forecasters AutoARIMA AutoETS --n-jobs 48 \
    --out $R/lssh99-alternatives-8585c7bf/pt && echo "PT DONE $(date)"
$PY scripts/pt_window.py --benchmark sim --deseasonalise --forecasters AutoARIMA AutoETS --n-jobs 48 \
    --out $R/sim-alternatives-8585c7bf/pt && echo "PT SIM DONE $(date)"
$PY scripts/sl_window.py --deseasonalise --forecasters AutoARIMA AutoETS SCUM --n-jobs 48 \
    --out $R/lssh99-alternatives-8585c7bf/superlearner && echo "SL DONE $(date)"
$PY scripts/sl_window.py --benchmark sim --deseasonalise --forecasters AutoARIMA AutoETS SCUM --n-jobs 48 \
    --out $R/sim-alternatives-8585c7bf/superlearner && echo "SL SIM DONE $(date)"
echo "ALT QUEUE DONE $(date)"

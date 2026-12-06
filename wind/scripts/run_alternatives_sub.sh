#!/bin/bash
# AveW (and from its fits Pesaran-Timmermann cross-validation and inverse-MSFE weights), then the super
# learners, for AutoARIMA and AutoETS on GIFT-Eval and fev-bench sub-daily: low priority. Waits until the
# 1-minute load average is below 58 (of 64 cores), runs with 4 workers at nice 19, and resumes.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
J=${J:-4}
wait_load() { while [ "$(awk '{print int($1)}' /proc/loadavg)" -ge 58 ]; do sleep 600; done; }
for b in fevsub giftsub; do
    wait_load
    nice -n 19 $PY -W ignore scripts/avew_window.py --benchmark $b --deseasonalise --forecasters AutoARIMA AutoETS \
        --n-jobs $J --out $RESULTS/$b-alternatives-8585c7bf/avew && echo "$b AveW DONE $(date)"
    nice -n 19 $PY -W ignore scripts/avew_score.py --benchmark $b --forecasters AutoARIMA AutoETS
done
for b in fevsub giftsub; do
    wait_load
    nice -n 19 $PY -W ignore scripts/sl_window.py --benchmark $b --deseasonalise --forecasters AutoARIMA AutoETS \
        --n-jobs $J --out $RESULTS/$b-alternatives-8585c7bf/superlearner && echo "$b SL DONE $(date)"
    nice -n 19 $PY -W ignore scripts/sl_score.py --benchmark $b --forecasters AutoARIMA AutoETS
done
echo "RUN FINISHED $(date)"

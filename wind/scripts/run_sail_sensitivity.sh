#!/bin/bash
# SAIL-6 sensitivity (residual lookback x weight exponent) and leave-one-forecaster-out ablation, test origins
# 30..59, from the stored window runs (no new fits). Output results/aeon-8585c7bf/stew-train/sensitivity/<bm>/
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
export OMP_NUM_THREADS=1
SAIL="AutoARIMA AutoCES AutoETS AutoTAR DOTM ARLongDiff"
O=results/aeon-8585c7bf/stew-train/sensitivity
for b in lssh99 m4long giftsub fevsub; do
  (
    nice -19 $PY -W ignore scripts/stew_train.py --benchmark $b --warm 0 --pool $SAIL \
        --stats rel_mse_last10 rel_mse_last25 rel_mse_last50 rel_mse_last100 rel_mse_last200 rel_mse \
        --alphas 0 0.5 1 2 4 8 16 --out $O/$b/grid > $O/$b.grid.log 2>&1
    for m in $SAIL; do
      nice -19 $PY -W ignore scripts/stew_train.py --benchmark $b --warm 0 --pool ${SAIL/$m/} \
          --stats rel_mse_last50 --alphas 4 --out $O/$b/drop_$m > $O/$b.drop_$m.log 2>&1
    done
    echo "$b DONE $(date)" >> $O/done.log
  ) &
done
wait

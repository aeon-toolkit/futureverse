#!/bin/bash
# DHR again on all four collections with each Fourier frequency once (the first run's duplicate weekly/daily
# harmonics made 12 GIFT-Eval/fev-bench series rank deficient; that run is kept as DHR-collinear.csv).
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
J=${J:-36}
SF=/local/ajb2u23/venvs/sf-main/bin/python
for b in fevsub giftsub lssh99 m4long; do
    $SF -W ignore scripts/stats_baselines.py --benchmark $b --models DHR --n-jobs $J && echo "$b DHR DONE $(date)"
done
echo "RUN FINISHED $(date)"

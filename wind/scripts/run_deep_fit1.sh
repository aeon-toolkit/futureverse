#!/bin/bash
# Deep learners fitted once per series (at origin 30), forecasting origins 30..59: Section 6.2, all collections.
# One process per listed GPU (shard k of n), cheapest models first, LSSH-98 first (compared with the existing
# refit-every-origin results), then fev-bench, GIFT-Eval and long M4 (the paper's 423). Resumable.
#   GPUS="0 2 3" bash scripts/run_deep_fit1.sh   (log: $RESULTS/deep_fit1_<gpu>.log)
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
PY=/local/ajb2u23/venvs/horizon-fm/bin/python
R=/local/ajb2u23/Results/Forecasting
GPUS=(${GPUS:-0 2 3})
N=${#GPUS[@]}
for k in "${!GPUS[@]}"; do
    (
    for b in lssh98 fevsub giftsub m4long; do
        CUDA_VISIBLE_DEVICES=${GPUS[$k]} nice $PY scripts/deep_onestep.py --benchmark $b --fit-once --origins 30 60 \
            --models NBEATS NHITS DLinear TiDE TimesNet PatchTST --shard $k --nshards $N
    done
    echo "RUN FINISHED $(date)"
    ) > $R/deep_fit1_${GPUS[$k]}.log 2>&1 &
done
wait

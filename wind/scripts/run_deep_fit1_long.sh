#!/bin/bash
# Deep learners trained once per series (origin 30) with a longer input, after an internal review: the input
# covers two of the longest seasonal cycles, a week for a daily cycle (hourly 336 instead of 96):
#   min(2048, max(48, 4 m, 2 m_long), n // 2),  m_long = 7 m for m in {24, 48, 96, 144, 288}, else m.
# Otherwise as run_deep_fit1.sh. Output <benchmark>-deep/<model>_fit1L_<shard>.csv; the original *_fit1_*
# results are untouched. Fast models first, then TimesNet and PatchTST. Resumable per series. PatchTST with an
# input over 512 trains on 1024*512/input windows per batch (the default 1,024 runs out of memory on 16 GB).
#   GPUS="0 1 2 3" bash scripts/run_deep_fit1_long.sh     (log: $RESULTS/deep_fit1L_<gpu>.log)
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
PY=/local/ajb2u23/venvs/horizon-fm/bin/python
R=/local/ajb2u23/Results/Forecasting
GPUS=(${GPUS:-0 1 2 3})
N=${#GPUS[@]}
for k in "${!GPUS[@]}"; do
    (
    export CUDA_VISIBLE_DEVICES=${GPUS[$k]} OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    for models in "NBEATS NHITS TiDE DLinear" "TimesNet" "PatchTST"; do
        for b in lssh98 fevsub giftsub m4long; do
            nice $PY scripts/deep_onestep.py --benchmark $b --fit-once --long-input --origins 30 60 \
                --models $models --shard $k --nshards $N && echo "STAGE DONE $b $models $(date)"
        done
    done
    echo "RUN FINISHED $(date)"
    ) > $R/deep_fit1L_${GPUS[$k]}.log 2>&1 &
done
wait

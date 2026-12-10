#!/bin/bash
# Deep learners refitted at every test origin (30..59), rolling one step: the LSSH-98 protocol, on all collections.
# One chain per GPU (shard k of n), cheapest models first. Reuses what already exists:
#   LSSH-98 N-BEATS/N-HiTS (lssh98-deep-neuralforecast, same config); GIFT-Eval N-BEATS/N-HiTS/PatchTST at 40..59
#   (<model>_<shard>.csv), completed here with 30..39 (<model>_o30_<shard>.csv).
# New runs write <benchmark>-deep/<model>_<shard>.csv (origins 30..59). Resumable per series.
#   GPUS="0 1 2 3" bash scripts/run_deep_refit30.sh     (log: $RESULTS/deep_refit30_<gpu>.log)
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
PY=/local/ajb2u23/venvs/horizon-fm/bin/python
R=/local/ajb2u23/Results/Forecasting
GPUS=(${GPUS:-0 1 2 3})
N=${#GPUS[@]}
for k in "${!GPUS[@]}"; do
    (
    export CUDA_VISIBLE_DEVICES=${GPUS[$k]} OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
    D="--shard $k --nshards $N"
    run() { nice $PY scripts/deep_onestep.py "$@" $D && echo "STAGE DONE $* $(date)"; }
    # 1. TiDE (fastest)
    for b in lssh98 fevsub giftsub m4long; do run --benchmark $b --origins 30 60 --models TiDE; done
    # 2. N-BEATS and N-HiTS (LSSH-98 already done)
    run --benchmark fevsub --origins 30 60 --models NBEATS NHITS
    run --benchmark giftsub --origins 30 40 --tag _o30 --models NBEATS NHITS
    run --benchmark m4long --origins 30 60 --models NBEATS NHITS
    # 3. DLinear (5,000 steps)
    for b in lssh98 fevsub giftsub m4long; do run --benchmark $b --origins 30 60 --models DLinear; done
    # 4. PatchTST and TimesNet (slowest)
    run --benchmark giftsub --origins 40 60 --models PatchTST
    run --benchmark giftsub --origins 30 40 --tag _o30 --models PatchTST
    for b in lssh98 fevsub m4long; do run --benchmark $b --origins 30 60 --models PatchTST; done
    for b in lssh98 fevsub giftsub m4long; do run --benchmark $b --origins 30 60 --models TimesNet; done
    echo "RUN FINISHED $(date)"
    ) > $R/deep_refit30_${GPUS[$k]}.log 2>&1 &
done
wait

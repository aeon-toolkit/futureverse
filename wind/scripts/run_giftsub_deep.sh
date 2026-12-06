#!/bin/bash
# Deep learners on GIFT sub-daily (deep_onestep.py), two processes per GPU:
# a: NBEATS then NHITS; b: PatchTST, DLinear, NLinear. Resumes per series.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
D=/local/ajb2u23/Results/Forecasting/giftsub-deep
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 /local/ajb2u23/venvs/horizon-fm/bin/python scripts/deep_onestep.py \
      --benchmark giftsub --shard $g --nshards 4 --models NBEATS NHITS >> $D/log_${g}a.txt 2>&1 &
  CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 /local/ajb2u23/venvs/horizon-fm/bin/python scripts/deep_onestep.py \
      --benchmark giftsub --shard $g --nshards 4 --models PatchTST DLinear NLinear >> $D/log_${g}b.txt 2>&1 &
done
wait
echo "RUN FINISHED $(date)" >> $D/log_done.txt

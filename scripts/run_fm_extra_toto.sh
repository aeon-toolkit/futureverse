#!/bin/bash
# Toto alone (GPU 1), after the first attempt ran out of GPU memory: GIFT sub-daily, LSSH-98, long M4.
cd "$(dirname "$0")/.."
for b in giftsub lssh98 m4long; do
  CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 $VENVS/wind-toto/bin/python scripts/fm_extra.py toto --benchmark $b
done > $RESULTS/fm_extra_toto.log 2>&1

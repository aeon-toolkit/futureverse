#!/bin/bash
# Toto-1.0 rerun on LSSH-98 and long M4 with equal-length batches (the first runs padded short series
# within a batch and are kept as toto.padbug.csv). GIFT sub-daily is unaffected (all contexts 4,096).
cd "$(dirname "$0")/.."
for b in lssh98 m4long; do
  CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 $VENVS/wind-toto/bin/python scripts/fm_extra.py toto --benchmark $b
done > $RESULTS/fm_toto_rerun.log 2>&1

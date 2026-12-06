#!/bin/bash
# Toto-1.0 rerun on LSSH-98 and long M4 with equal-length batches (the first runs padded short series
# within a batch and are kept as toto.padbug.csv). GIFT sub-daily is unaffected (all contexts 4,096).
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
for b in lssh98 m4long; do
  CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 /local/ajb2u23/venvs/horizon-toto/bin/python scripts/fm_extra.py toto --benchmark $b
done > /local/ajb2u23/Results/Forecasting/fm_toto_rerun.log 2>&1

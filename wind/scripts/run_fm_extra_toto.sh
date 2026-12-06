#!/bin/bash
# Toto alone (GPU 1), after the first attempt ran out of GPU memory: GIFT sub-daily, LSSH-98, long M4.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
for b in giftsub lssh98 m4long; do
  CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 /local/ajb2u23/venvs/horizon-toto/bin/python scripts/fm_extra.py toto --benchmark $b
done > /local/ajb2u23/Results/Forecasting/fm_extra_toto.log 2>&1

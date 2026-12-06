#!/bin/bash
# TimesFM-2.5 (GPU 0) and Toto (GPU 1), zero-shot, on GIFT sub-daily, LSSH-98 and long M4 (fm_extra.py).
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
R=/local/ajb2u23/Results/Forecasting
for m in timesfm toto; do
  g=0; [ $m = toto ] && g=1
  ( for b in giftsub lssh98 m4long; do
      CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 /local/ajb2u23/venvs/horizon-$m/bin/python scripts/fm_extra.py $m --benchmark $b
    done ) > $R/fm_extra_$m.log 2>&1 &
done
wait

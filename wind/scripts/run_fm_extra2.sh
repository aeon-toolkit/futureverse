#!/bin/bash
# Newest zero-shot foundation models (fm_extra.py) on GIFT sub-daily, LSSH-98 and long M4:
# GPU 2: TimesFM-3 then Timestral-209M; GPU 3: Toto-2.0-2.5B.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
R=/local/ajb2u23/Results/Forecasting
V=/local/ajb2u23/venvs
run() { m=$1; e=$2; g=$3; for b in giftsub lssh98 m4long; do
  HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 $V/horizon-$e/bin/python scripts/fm_extra.py $m --benchmark $b
done >> $R/fm_extra_$m.log 2>&1; }
( run timesfm3 timesfm 2; run timestral timestral 2 ) &
run toto2 toto2 3 &
wait

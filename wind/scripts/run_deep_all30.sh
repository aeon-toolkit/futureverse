#!/bin/bash
# Deep learners on test origins 30..59 everywhere, one chain per GPU, after run_giftsub_deep.sh (40..59):
# 1. GIFT sub-daily origins 30..39 for N-BEATS, N-HiTS, PatchTST, DLinear (<model>_o30_<shard>.csv);
# 2. fev sub-daily, 30..59: N-BEATS, N-HiTS, PatchTST, DLinear;
# 3. TiDE and TimesNet, 30..59, on LSSH-98, GIFT sub-daily and fev sub-daily. NLinear dropped.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
R=/local/ajb2u23/Results/Forecasting; PYF=/local/ajb2u23/venvs/horizon-fm/bin/python
until grep -q "RUN FINISHED" $R/giftsub-deep/log_done.txt 2>/dev/null; do sleep 300; done
for g in 0 1 2 3; do
  ( export CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2
    D="--shard $g --nshards 4"
    $PYF scripts/deep_onestep.py --benchmark giftsub --origins 30 40 --tag _o30 $D \
        --models NBEATS NHITS PatchTST DLinear >> $R/giftsub-deep/log_o30_$g.txt 2>&1
    $PYF scripts/deep_onestep.py --benchmark fevsub --origins 30 60 $D \
        --models NBEATS NHITS PatchTST DLinear >> $R/fevsub-deep/log_$g.txt 2>&1
    $PYF scripts/deep_onestep.py --benchmark lssh98 --origins 30 60 $D --models TiDE TimesNet >> $R/lssh98-deep/log_$g.txt 2>&1
    $PYF scripts/deep_onestep.py --benchmark giftsub --origins 30 60 $D --models TiDE TimesNet >> $R/giftsub-deep/log_more_$g.txt 2>&1
    $PYF scripts/deep_onestep.py --benchmark fevsub --origins 30 60 $D --models TiDE TimesNet >> $R/fevsub-deep/log_more_$g.txt 2>&1
  ) &
done
wait
echo "RUN FINISHED $(date)" >> $R/deep_all30_done.txt

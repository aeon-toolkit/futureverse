#!/bin/bash
# TiDE and TimesNet (neuralforecast library defaults plus standard scaling, the LSSH-98 deep protocol) on
# LSSH-98 (test origins 30..59, as the paper's deep-learning table) and GIFT sub-daily (40..59), one process
# per GPU, after the GIFT sub-daily deep run (run_giftsub_deep.sh) has finished.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
R=/local/ajb2u23/Results/Forecasting
until grep -q "RUN FINISHED" $R/giftsub-deep/log_done.txt 2>/dev/null; do sleep 300; done
PYF=/local/ajb2u23/venvs/horizon-fm/bin/python
for g in 0 1 2 3; do
  ( CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 $PYF scripts/deep_onestep.py --benchmark lssh98 --origins 30 60 \
        --shard $g --nshards 4 --models TiDE TimesNet >> $R/lssh98-deep/log_$g.txt 2>&1
    CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 $PYF scripts/deep_onestep.py --benchmark giftsub \
        --shard $g --nshards 4 --models TiDE TimesNet >> $R/giftsub-deep/log_more_$g.txt 2>&1 ) &
done
wait
echo "RUN FINISHED $(date)" >> $R/lssh98-deep/log_done.txt

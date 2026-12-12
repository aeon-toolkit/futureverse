#!/bin/bash
# Foundation models zero-shot on fev sub-daily (test origins 30..59), one after another on GPU ${GPU:-2}.
cd "$(dirname "$0")/.."
V=$VENVS; export CUDA_VISIBLE_DEVICES=${GPU:-2} OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
for m in timesfm timesfm3; do $V/wind-timesfm/bin/python scripts/fm_extra.py $m --benchmark fevsub; done
$V/wind-toto2/bin/python scripts/fm_extra.py toto2 --benchmark fevsub
$V/wind-timestral/bin/python scripts/fm_extra.py timestral --benchmark fevsub
$V/wind-toto/bin/python scripts/fm_extra.py toto --benchmark fevsub
for m in chronos2 tirex; do $V/wind-fm/bin/python scripts/fm_m4long.py $m --device cuda --benchmark fevsub; done
$V/wind-moirai/bin/python scripts/fm_m4long.py moirai --device cuda --benchmark fevsub
echo "RUN FINISHED $(date)"

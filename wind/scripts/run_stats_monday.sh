#!/bin/bash
# Priority 1 (Section 6.1): statistical baselines fitted to the whole series, test origins 30..59, on the four
# collections. Cheapest first; all resumable. J workers per model (default 48: set lower while the machine is
# shared). Log: $RESULTS/stats_monday.log
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
J=${J:-48}
SF=/local/ajb2u23/venvs/sf-main/bin/python
PR=/local/ajb2u23/venvs/prophet/bin/python
for b in fevsub lssh99 giftsub m4long; do
    $PR -W ignore scripts/stats_baselines.py --benchmark $b --models Prophet --n-jobs $J && echo "$b Prophet DONE $(date)"
    $SF -W ignore scripts/stats_baselines.py --benchmark $b --models MSTL-ETS DHR --n-jobs $J && echo "$b MSTL-ETS DHR DONE $(date)"
done
# TBATS on the whole series (window 0) where only its windows exist
for b in fevsub lssh99 giftsub; do
    $PY -W ignore scripts/lssh99_window.py --benchmark $b --forecasters TBATS --windows 0 --first-origin 30 \
        --n-jobs $J --out $RESULTS/$b-window-resid-8585c7bf && echo "$b TBATS whole DONE $(date)"
done
for b in fevsub lssh99 giftsub m4long; do
    $SF -W ignore scripts/stats_baselines.py --benchmark $b --models AutoMFLES --n-jobs $J && echo "$b AutoMFLES DONE $(date)"
done
echo "RUN FINISHED $(date)"

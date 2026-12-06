#!/bin/bash
# OLS AR(p) window methods (whole, WIND, AveW, Pesaran-Timmermann, Inoue-Jin-Rossi) on LSSH-99, sim, long M4.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
for b in lssh99 sim m4long; do
  $PY -W ignore scripts/ar_methods.py --benchmark $b --n-jobs 8 --out $RESULTS/$b-alternatives-8585c7bf/ar && echo "AR $b DONE $(date)"
done
echo "RUN FINISHED $(date)"

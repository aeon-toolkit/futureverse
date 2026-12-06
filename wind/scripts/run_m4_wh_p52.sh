#!/bin/bash
# M4 weekly and hourly (773 series) with weekly period 52 and the M4 seasonality test without
# R's lag.max cap, so the deseasonalised members can treat weekly series as seasonal. Members: the
# 8 of m4_stew.py plus ARLong and ARLongDiff. Whole series for all 773 (test and val); the default
# window grid on series >= 500 points, as m4_stew.py. Scored by m4_stew_nohold.py --wh-store.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
export M_COMP_SEASON_TEST_NO_LAGMAX=1
OUT=$RESULTS/m4-wh-p52-8585c7bf
M="AutoARIMA AutoCES AutoETS AutoTAR CES DOTM Theta SETAR ARLong ARLongDiff"
COMMON="--deseasonalise --period weekly=52 --ids $RESULTS/m4-wh-ids.txt --n-jobs ${N_JOBS:-8} --out $OUT"
$PY scripts/m4_window.py --forecasters $M --windows 0 --min-length 1 $COMMON && echo "WHOLE DONE $(date)"
$PY scripts/m4_window.py --forecasters $M --min-length 500 $COMMON && echo "WINDOWS DONE $(date)"
echo "RUN FINISHED $(date)"

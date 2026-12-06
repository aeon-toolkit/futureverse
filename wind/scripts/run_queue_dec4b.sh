#!/bin/bash
# Continues run_queue_dec4.sh lane B after its GIFT sub-daily uncapped-test reruns failed (series names
# with spaces split by the shell; now read with --problems-file), and its long-M4 TVP run was stopped to
# run them first: the six deseasonalised members on GIFT sub-daily with the uncapped seasonality test,
# then TVP on the 761 long M4 series (resumes).
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
W="0 50 100 200 300 500 750 1000 1500 2000 3000 5000 7500"
WT="50 100 200 300 500 750 1000 1500 2000"
J=48
G="--benchmark giftsub --deseasonalise --n-jobs $J --problems-file $RESULTS/giftsub-p24plus.lines --out $RESULTS/giftsub-window-resid-nolagmax-8585c7bf"
M_COMP_SEASON_TEST_NO_LAGMAX=1 $PY scripts/lssh99_window.py $G --forecasters Theta CES AutoTAR AutoARIMA TVPDiff --windows $W \
  && echo "GIFTSUB NOLAGMAX DONE $(date)"
M_COMP_SEASON_TEST_NO_LAGMAX=1 $PY scripts/lssh99_window.py $G --forecasters TVP --windows $WT && echo "GIFTSUB TVP NOLAGMAX DONE $(date)"
$PY scripts/lssh99_window.py --benchmark m4long --deseasonalise --n-jobs $J --forecasters TVP --windows $WT \
    --out $RESULTS/m4long-window-resid-8585c7bf && echo "M4LONG TVP DONE $(date)"
echo "RUN FINISHED $(date)"

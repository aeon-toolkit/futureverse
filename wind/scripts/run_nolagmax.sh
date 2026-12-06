#!/bin/bash
# Rerun the deseasonalised STEW members (AutoARIMA, AutoTAR, CES, Theta, TVP, TVPDiff) with the M4
# seasonality test without R's lag.max cap (M_COMP_SEASON_TEST_NO_LAGMAX=1), on the series with
# period >= 24 (the only ones the cap can affect), into <benchmark>-window-resid-nolagmax-8585c7bf.
# Scored by stew_train.py --override-store. Same windows as the residual stores. Stage A on 8 cores
# now (LSSH and long M4 without TVP); stage B on 56 once the GIFT sub-daily run has finished:
# ARLong/ARLongDiff on GIFT sub-daily (original store), LSSH TVP, then GIFT sub-daily.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
export M_COMP_SEASON_TEST_NO_LAGMAX=1
W="0 50 100 200 300 500 750 1000 1500 2000 3000 5000 7500"
WT="50 100 200 300 500 750 1000 1500 2000"
M="Theta CES AutoTAR AutoARIMA TVPDiff"
run() { b=$1; j=$2; shift 2; $PY scripts/lssh99_window.py --benchmark $b --deseasonalise \
    --problems $(cat $RESULTS/$b-p24plus.txt) --n-jobs $j --out $RESULTS/$b-window-resid-nolagmax-8585c7bf "$@"; }
run lssh99 8 --forecasters $M --windows $W && echo "LSSH DONE $(date)"
run m4long 8 --forecasters $M --windows $W && echo "M4LONG DONE $(date)"
until grep -q "RUN FINISHED" scripts/run_giftsub_window.log; do sleep 300; done
unset M_COMP_SEASON_TEST_NO_LAGMAX
$PY scripts/lssh99_window.py --benchmark giftsub --forecasters ARLong ARLongDiff --windows $W --n-jobs 56 \
    --out $RESULTS/giftsub-window-resid-8585c7bf && echo "GIFTSUB ARLONG DONE $(date)"
export M_COMP_SEASON_TEST_NO_LAGMAX=1
run lssh99 56 --forecasters TVP --windows $WT && echo "LSSH TVP DONE $(date)"
run giftsub 56 --forecasters $M --windows $W && echo "GIFTSUB DONE $(date)"
run giftsub 56 --forecasters TVP --windows $WT && echo "GIFTSUB TVP DONE $(date)"
echo "RUN FINISHED $(date)"

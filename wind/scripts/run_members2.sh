#!/bin/bash
# More STEW members: Naive and SNaive (whole series only: windows do not change them) and FourTheta
# (4Theta, branch ajb/four-theta 7ff22023f; full window grid; handles seasonality itself, its test
# has no lag.max cap) on the one-step benchmarks' residual stores, then on M4 (whole series for all
# 100,000 in the holdout store, windows on series >= 500, and the weekly/hourly period-52 store),
# then TVP on the 761 long M4 series (it was missing there). Starts on 8 cores after stage A of
# run_nolagmax.sh; TVP waits for run_nolagmax.sh to finish and uses 48.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
W="0 50 100 200 300 500 750 1000 1500 2000 3000 5000 7500"
J=${N_JOBS:-8}
until grep -q "M4LONG DONE" scripts/run_nolagmax.log; do sleep 120; done
for b in lssh99 elecd m4long giftsub; do
  if [ $b = giftsub ]; then until grep -q "RUN FINISHED" scripts/run_giftsub_window.log; do sleep 300; done; fi
  OUT=$RESULTS/$b-window-resid-8585c7bf
  $PY scripts/lssh99_window.py --benchmark $b --deseasonalise --forecasters Naive SNaive --windows 0 --n-jobs $J --out $OUT \
   && $PY scripts/lssh99_window.py --benchmark $b --deseasonalise --forecasters FourTheta --windows $W --n-jobs $J --out $OUT \
   && echo "$b DONE $(date)"
done
M="Naive SNaive FourTheta"
$PY scripts/m4_window.py --deseasonalise --forecasters $M --windows 0 --min-length 0 --n-jobs $J \
    --out $RESULTS/m4-holdout-8585c7bf && echo "M4 WHOLE DONE $(date)"
$PY scripts/m4_window.py --deseasonalise --forecasters FourTheta --min-length 500 --n-jobs $J \
    --out $RESULTS/m4-window-stew-8585c7bf && echo "M4 WINDOWS DONE $(date)"
M_COMP_SEASON_TEST_NO_LAGMAX=1 $PY scripts/m4_window.py --deseasonalise --forecasters $M --windows 0 --min-length 1 \
    --period weekly=52 --ids $RESULTS/m4-wh-ids.txt --n-jobs $J --out $RESULTS/m4-wh-p52-8585c7bf \
 && M_COMP_SEASON_TEST_NO_LAGMAX=1 $PY scripts/m4_window.py --deseasonalise --forecasters FourTheta --min-length 500 \
    --period weekly=52 --ids $RESULTS/m4-wh-ids.txt --n-jobs $J --out $RESULTS/m4-wh-p52-8585c7bf && echo "M4 WH DONE $(date)"
until grep -q "RUN FINISHED" scripts/run_nolagmax.log; do sleep 300; done
$PY scripts/lssh99_window.py --benchmark m4long --deseasonalise --forecasters TVP \
    --windows 50 100 200 300 500 750 1000 1500 2000 --n-jobs 48 \
    --out $RESULTS/m4long-window-resid-8585c7bf && echo "M4LONG TVP DONE $(date)"
echo "RUN FINISHED $(date)"

#!/bin/bash
# Replaces run_nolagmax.sh and run_members2.sh (same runs; reruns skip fits already written) once the
# GIFT sub-daily run had finished, so that the free cores are used at once. Two lanes:
# A (8 cores): deseasonalised members with the uncapped seasonality test on LSSH and long M4
#   (period >= 24) into <benchmark>-window-resid-nolagmax-8585c7bf.
# B (48 cores), in order: ARLong/ARLongDiff on GIFT sub-daily; Naive, SNaive (whole series) and
#   FourTheta (window grid) on the four one-step benchmarks; the uncapped-test reruns of TVP on LSSH and
#   of all six members on GIFT sub-daily; Naive, SNaive, FourTheta on M4 (holdout store, windows on
#   series >= 500, weekly/hourly period-52 store); TVP on the 761 long M4 series.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
W="0 50 100 200 300 500 750 1000 1500 2000 3000 5000 7500"
WT="50 100 200 300 500 750 1000 1500 2000"
D="Theta CES AutoTAR AutoARIMA TVPDiff"
win() { b=$1; j=$2; shift 2; $PY scripts/lssh99_window.py --benchmark $b --deseasonalise --n-jobs $j "$@"; }
nolag() { b=$1; j=$2; shift 2; M_COMP_SEASON_TEST_NO_LAGMAX=1 win $b $j \
    --problems $(cat $RESULTS/$b-p24plus.txt) --out $RESULTS/$b-window-resid-nolagmax-8585c7bf "$@"; }
store() { echo $RESULTS/$1-window-resid-8585c7bf; }

( nolag lssh99 8 --forecasters $D --windows $W && echo "A: LSSH NOLAGMAX DONE $(date)"
  nolag m4long 8 --forecasters $D --windows $W && echo "A: M4LONG NOLAGMAX DONE $(date)" ) &

J=48
win giftsub $J --forecasters ARLong ARLongDiff --windows $W --out $(store giftsub) && echo "B: GIFTSUB ARLONG DONE $(date)"
for b in lssh99 elecd giftsub m4long; do
  win $b $J --forecasters Naive SNaive --windows 0 --out $(store $b) \
  && win $b $J --forecasters FourTheta --windows $W --out $(store $b) && echo "B: $b NEW MEMBERS DONE $(date)"
done
nolag lssh99 $J --forecasters TVP --windows $WT && echo "B: LSSH TVP NOLAGMAX DONE $(date)"
nolag giftsub $J --forecasters $D --windows $W && echo "B: GIFTSUB NOLAGMAX DONE $(date)"
nolag giftsub $J --forecasters TVP --windows $WT && echo "B: GIFTSUB TVP NOLAGMAX DONE $(date)"
M="Naive SNaive FourTheta"
$PY scripts/m4_window.py --deseasonalise --forecasters $M --windows 0 --min-length 0 --n-jobs $J \
    --out $RESULTS/m4-holdout-8585c7bf && echo "B: M4 WHOLE DONE $(date)"
$PY scripts/m4_window.py --deseasonalise --forecasters FourTheta --min-length 500 --n-jobs $J \
    --out $RESULTS/m4-window-stew-8585c7bf && echo "B: M4 WINDOWS DONE $(date)"
export M_COMP_SEASON_TEST_NO_LAGMAX=1
$PY scripts/m4_window.py --deseasonalise --forecasters $M --windows 0 --min-length 1 --period weekly=52 \
    --ids $RESULTS/m4-wh-ids.txt --n-jobs $J --out $RESULTS/m4-wh-p52-8585c7bf \
 && $PY scripts/m4_window.py --deseasonalise --forecasters FourTheta --min-length 500 --period weekly=52 \
    --ids $RESULTS/m4-wh-ids.txt --n-jobs $J --out $RESULTS/m4-wh-p52-8585c7bf && echo "B: M4 WH DONE $(date)"
unset M_COMP_SEASON_TEST_NO_LAGMAX
win m4long $J --forecasters TVP --windows $WT --out $(store m4long) && echo "B: M4LONG TVP DONE $(date)"
wait
echo "RUN FINISHED $(date)"

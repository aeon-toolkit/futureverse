#!/bin/bash
# M4 multi-step for the 468 daily and weekly series of the long-M4 one-step collection (the 761),
# with the LSSH seasonal periods (daily 7, weekly 52) so that the matched comparison in Table 1 differs
# only in the protocol. Test split only (WIND uses the median; no holdout needed).
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
OUT=$RESULTS/m4-761-lsshperiods-8585c7bf
COMMON="--period daily=7 weekly=52 --ids $RESULTS/m4-761-dw-ids.txt --splits test --min-length 1 --n-jobs ${N_JOBS:-16} --out $OUT"
$PY scripts/m4_window.py --deseasonalise --forecasters AutoARIMA AutoETS AutoTAR SETAR $COMMON && echo "STATS DONE $(date)"
$PY scripts/m4_window.py --forecasters SCUM $COMMON && echo "M4 761 LSSH PERIODS DONE $(date)"

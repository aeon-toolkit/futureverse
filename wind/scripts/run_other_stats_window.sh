#!/bin/bash
# 1. SCUM members (whole series) at the m4long test origins, for SCUM with
#    windowed members on the long M4 series.
# 2. The window experiment for aeon's other statistical forecasters (and SCUM
#    as a whole) on LSSH-99 and m4long: AutoCES, CES, DOTM, Theta, TAR, AutoTAR,
#    SCUM. TVP is left out (about 80 CPU hours for the LSSH-99 whole-series fits
#    alone). aeon 8585c7bf.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
W="0 50 100 200 300 500 750 1000 1500 2000 3000 5000 7500"
F="Theta CES AutoCES DOTM TAR AutoTAR SCUM"
$PY scripts/scum_members.py m4long --n-jobs 32 --out $RESULTS/scum-members-m4long-8585c7bf \
    && echo "M4LONG SCUM MEMBERS DONE $(date)"
$PY scripts/lssh99_window.py --benchmark m4long --deseasonalise --forecasters $F \
    --windows $W --n-jobs 32 --out $RESULTS/m4long-window-8585c7bf && echo "M4LONG OTHER DONE $(date)"
$PY scripts/lssh99_window.py --deseasonalise --forecasters $F \
    --windows $W --n-jobs 32 --out $RESULTS/lssh99-window-fitstats-8585c7bf && echo "LSSH99 OTHER DONE $(date)"

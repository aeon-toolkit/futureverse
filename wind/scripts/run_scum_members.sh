#!/bin/bash
# SCUM's members fitted separately (whole series), LSSH-99 test origins and the
# M4 series with >= 500 points, aeon 8585c7bf. For SCUM-with-windowed-member variants.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
export CUDA_VISIBLE_DEVICES=""
OUT=$RESULTS/scum-members-8585c7bf
$PY scripts/scum_members.py lssh99 --n-jobs 32 --out $OUT && echo "LSSH99 SCUM MEMBERS DONE $(date)"
$PY scripts/scum_members.py m4 --n-jobs 32 --out $OUT && echo "M4 SCUM MEMBERS DONE $(date)"

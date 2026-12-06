#!/bin/bash
# Differenced RF (iterative_diff, s2s_diff, direct_diff) on M4 and LSSH-99, beside
# the level runs. Waits for every level RF run to finish first.
set -euo pipefail
cd "$(dirname "$0")/.."
while pgrep -f '^bash scripts/[r]un_(m4_randf_s2s|m4_randf_direct_sample|lssh99_randf_s2s).sh' >/dev/null; do sleep 60; done
source env.sh
check_worktree
M4=$RESULTS/m4-randf-s2s-8585c7bf
LS=$RESULTS/lssh99-randf-s2s-8585c7bf
J=${N_JOBS:-60}
$PY scripts/randf_diff.py m4 --methods iterative_diff s2s_diff --n-jobs $J --out "$M4" > "$M4/diff.log" 2>&1
$PY scripts/randf_diff.py m4 --methods direct_diff --freqs hourly yearly quarterly weekly \
    --ids-file "$M4/direct_sample.csv" --n-jobs $J --out "$M4" > "$M4/direct_diff.log" 2>&1
$PY scripts/randf_diff.py lssh99 --n-jobs $J --out "$LS" > "$LS/diff.log" 2>&1
echo finished

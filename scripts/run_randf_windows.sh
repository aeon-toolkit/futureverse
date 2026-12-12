#!/bin/bash
# RF window-size study (iterative levels, s2s diff; windows 12 24 48 168 336) on
# M4 (direct subset) and LSSH-99. Waits for the FFORMA restriction fits first.
set -euo pipefail
cd "$(dirname "$0")/.."
while pgrep -f '^bash fforma/[r]un_restriction.sh' >/dev/null; do sleep 60; done
source env.sh
check_worktree
J=${N_JOBS:-60}
M4=$RESULTS/m4-randf-windows-8585c7bf
LS=$RESULTS/lssh99-randf-windows-8585c7bf
mkdir -p "$M4" "$LS"
$PY scripts/randf_windows.py m4 --ids-file "$RESULTS/m4-randf-s2s-8585c7bf/direct_sample.csv" \
    --n-jobs $J --out "$M4" > "$M4/run.log" 2>&1
$PY scripts/randf_windows.py lssh99 --n-jobs $J --out "$LS" > "$LS/run.log" 2>&1
echo finished

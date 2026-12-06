#!/bin/bash
# Direct RF beyond hourly: waits for run_m4_randf_s2s.sh to finish (both append
# to direct.csv), then yearly, quarterly, weekly in full, monthly 2000, daily 500.
set -euo pipefail
cd "$(dirname "$0")/.."
while pgrep -f '^bash scripts/[r]un_m4_randf_s2s.sh' >/dev/null; do sleep 60; done
source env.sh
check_worktree
OUT=$RESULTS/m4-randf-s2s-8585c7bf
$PY scripts/m4_randf_direct_sample.py --full yearly quarterly weekly \
    --sample monthly=2000 daily=500 --n-jobs ${N_JOBS:-60} --out "$OUT" > "$OUT/direct_sample.log" 2>&1
echo finished

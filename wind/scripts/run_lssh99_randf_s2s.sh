#!/bin/bash
# LSSH-99 multi-step RF (iterative, series-to-series, direct). Waits for the M4
# RF runs (run_m4_randf_s2s.sh, run_m4_randf_direct_sample.sh) to finish first.
set -euo pipefail
cd "$(dirname "$0")/.."
while pgrep -f '^bash scripts/[r]un_m4_randf_(s2s|direct_sample).sh' >/dev/null; do sleep 60; done
source env.sh
check_worktree
OUT=$RESULTS/lssh99-randf-s2s-8585c7bf
mkdir -p "$OUT"
$PY scripts/lssh99_randf_s2s.py --n-jobs ${N_JOBS:-60} --out "$OUT" > "$OUT/run.log" 2>&1
echo finished

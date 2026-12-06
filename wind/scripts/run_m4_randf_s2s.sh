#!/bin/bash
# Random forest on M4: series-to-series on all series, direct on hourly. The
# iterative arm is the stored RandF run (reproduced exactly on a pilot).
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
check_worktree
OUT=$RESULTS/m4-randf-s2s-8585c7bf
mkdir -p "$OUT"
$PY scripts/m4_randf_s2s.py --methods s2s --n-jobs ${S2S_JOBS:-48} --out "$OUT" > "$OUT/s2s.log" 2>&1 &
$PY scripts/m4_randf_s2s.py --methods direct --freqs hourly --n-jobs ${DIRECT_JOBS:-12} --out "$OUT" > "$OUT/direct.log" 2>&1 &
wait
echo finished

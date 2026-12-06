#!/bin/bash
# aeon SCUM on all 97 GIFT-Eval configurations: everything except electricity/15T
# first (~200 CPU-h), then electricity/15T short/medium/long (~345 CPU-h).
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
check_worktree
export GIFT_EVAL=/local/ajb2u23/Data/Forecasting/gift-eval
PYV=/local/ajb2u23/venv/gifteval/bin/python
OUT=$RESULTS/gifteval-scum-8585c7bf
mkdir -p "$OUT"
E15="electricity/15T/short electricity/15T/medium electricity/15T/long"
$PYV gifteval/run_gifteval.py --model scum --n-jobs ${N_JOBS:-60} --skip $E15 --out "$OUT" >> "$OUT/run.log" 2>&1
$PYV gifteval/run_gifteval.py --model scum --n-jobs ${N_JOBS:-60} --configs $E15 --out "$OUT" >> "$OUT/run.log" 2>&1
echo finished >> "$OUT/run.log"

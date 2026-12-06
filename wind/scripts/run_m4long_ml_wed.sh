#!/bin/bash
# Scheduled for Wednesday 25 November 2026, 00:30: ML regressors (Ridge, RF, DrCIF) on the long M4 series,
# rolling one step (for a long-M4 version of the Section 5.2 comparison). Cheapest first.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
check_worktree
start=$(date -d "2026-11-25 00:30" +%s); now=$(date +%s); [ $start -gt $now ] && sleep $((start - now))
# deprioritised (2026-11-24): wait for the bagged ETS runs to finish first
while ! grep -qE "RUN FINISHED" scripts/run_bagged_ets.log; do sleep 120; done
while ! grep -qE "ALT QUEUE2 DONE" scripts/run_alternatives_queue2.log; do sleep 120; done  # lowest priority (user, 2026-11-24)
echo "START $(date)"; uptime
$PY -W ignore scripts/m4long_ml_diff.py --models Ridge RF DrCIF --n-jobs ${N_JOBS:-56} \
    --out $RESULTS/m4long-ml-diff-8585c7bf && echo "M4LONG ML DONE $(date)"

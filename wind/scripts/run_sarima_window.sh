#!/bin/bash
# The window experiment for aeon's AutoSARIMA (branch ajb/sarima, in
# development) on LSSH-99 and the long M4 series. AutoSARIMA is fitted to the
# raw series with the seasonal period, so no deseasonalisation. The commit is
# pinned in its own worktree; set COMMIT to rerun on a later one.
#     COMMIT=667b53651 bash scripts/run_sarima_window.sh > scripts/run_sarima_window.log 2>&1
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
COMMIT=${COMMIT:-667b53651}
AEON=/local/ajb2u23/aeon-sarima-${COMMIT:0:7}
[ -d $AEON ] || git -C /home/ajb2u23/Code/aeon-forecasting worktree add --detach $AEON $COMMIT
[ -z "$(git -C $AEON status --porcelain)" ] || { echo "$AEON is dirty"; exit 1; }
export PYTHONPATH=$AEON CUDA_VISIBLE_DEVICES=""
W="0 50 100 200 300 500 750 1000 1500 2000 3000 5000 7500"
N=${N_JOBS:-24}
$PY scripts/lssh99_window.py --forecasters AutoSARIMA --windows $W --n-jobs $N \
    --out $RESULTS/lssh99-window-sarima-${COMMIT:0:7} && echo "LSSH99 SARIMA DONE $(date)"
$PY scripts/lssh99_window.py --benchmark m4long --forecasters AutoSARIMA --windows $W --n-jobs $N \
    --out $RESULTS/m4long-window-sarima-${COMMIT:0:7} && echo "M4LONG SARIMA DONE $(date)"

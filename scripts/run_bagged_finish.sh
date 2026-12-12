#!/bin/bash
# LSSH-99 bagged ETS only (sim and long M4 dropped, 2026-11-24): mark the run finished when it exits
while kill -0 1604962 2>/dev/null; do sleep 60; done
echo "BAGGED (LSSH-99 only) EXITED $(date)" >> scripts/run_bagged_ets.log
echo "RUN FINISHED $(date)" >> scripts/run_bagged_ets.log

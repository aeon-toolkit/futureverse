#!/bin/bash
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
until grep -q "M4 761 LSSH PERIODS DONE\|Traceback" scripts/run_m4_761_lssh_periods.log; do sleep 30; done
$PY -W ignore paper/m4_761_lssh_periods.py && $PY -W ignore paper/make_wind_tables.py | grep wind_main && echo "SCORED $(date)"

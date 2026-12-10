#!/bin/bash
# Test forecasts of WIND-SAIL-6, SAIL-6 on the whole series and WIND-ARLongDiff (stew_train.py, as audit_30_59.py),
# kept so that the CD diagram can score them by relative RMSE as well as MAE. Out: $RESULTS/cd-forecasts/<bm>/<run>.
cd /home/ajb2u23/Code/aeon-forecasting/local/windows
source env.sh
SAIL="AutoARIMA AutoCES AutoETS AutoTAR DOTM ARLongDiff"
C="--stats rel_mse_last50 --warm 0"
for bm in lssh99 m4long giftsub fevsub; do
    O=$RESULTS/cd-forecasts/$bm
    ( $PY -W ignore scripts/stew_train.py --benchmark $bm $C --level1 wind --pool $SAIL --out $O/SAIL-6 \
          --save-forecasts "rel_mse_last50 a=4"
      $PY -W ignore scripts/stew_train.py --benchmark $bm $C --level1 whole --pool $SAIL --out $O/SAIL-6_whole \
          --save-forecasts "rel_mse_last50 a=4"
      $PY -W ignore scripts/stew_train.py --benchmark $bm $C --level1 wind --pool ARLongDiff --out $O/ARLongDiff_wind \
          --save-forecasts "rel_mse_last50 a=1"
      echo "$bm DONE $(date)" ) > $RESULTS/cd-forecasts-$bm.log 2>&1 &
done
wait
# WIND-SAIL and SAIL (whole) at all 60 origins, for the validation-selection rule (paper/wind_when.py)
for bm in lssh99 m4long giftsub fevsub; do $PY -W ignore scripts/sail_all_origins.py $bm & done
wait

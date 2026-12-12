# Environment for the WIND/SAIL experiments. Source it from the repository root.
#   AEON     a clean checkout of aeon at $COMMIT (put on PYTHONPATH)
#   ENV      a Python environment with aeon's dependencies (numpy, pandas, scipy, numba, matplotlib, statsmodels)
#   RESULTS  where the runners write raw per-window forecasts (and where generators read them)
#   M4_HOME  the M4 data (tsf files and the official submissions under official/)
AEON=${AEON:-$HOME/Code/aeon}
COMMIT=8585c7bf9796a52b50e90f472c7c8718248eceea
ENV=${ENV:-$CONDA_PREFIX}
PY=${PY:-$ENV/bin/python}
export RESULTS=${RESULTS:-$PWD/raw}
export M4_HOME=${M4_HOME:-$PWD/data/m4}
export PYTHONPATH=$AEON
# numba does not notice changes across files: always a fresh cache
export NUMBA_CACHE_DIR=$(mktemp -d)

check_worktree() {
    if [ "$(git -C "$AEON" rev-parse HEAD)" != "$COMMIT" ] || [ -n "$(git -C "$AEON" status --porcelain)" ]; then
        echo "ABORT: $AEON is not a clean checkout of $COMMIT" >&2; exit 1
    fi
}
# data and environments used by the runners (not needed to rebuild the tables)
export DATA=${DATA:-$PWD/data}
export VENVS=${VENVS:-$HOME/venvs}

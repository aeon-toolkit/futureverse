import os

# horizon.cli pins every toolkit to one thread by setting NUMBA_NUM_THREADS at
# import. Pytest imports test modules one after another, so without this numba
# would be imported with its default first and see the variable change later
# (RuntimeError in numba's config reload). Set it before any test module imports.
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
